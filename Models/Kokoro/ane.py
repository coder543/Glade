"""Channel-first Kokoro graphs with exact valid-length normalization.

Instance normalization couples the entire utterance. Padding is excluded from
its statistics, and every convolution output is masked before the next kernel.
No independent waveform chunks or changed receptive fields are introduced.
"""
import torch
import copy
from torch import nn
from torch.nn import functional as F
FP32_NORMALIZATION = False


class Conv(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight = nn.Parameter(source.weight.detach().clone().unsqueeze(2))
        self.bias = nn.Parameter(source.bias.detach().clone()) if source.bias is not None else None
        self.stride = (1, source.stride[0])
        self.padding = (0, source.padding[0])
        self.dilation = (1, source.dilation[0])
        self.groups = source.groups
        self.transpose = isinstance(source, nn.ConvTranspose1d)
        self.output_padding = (0, source.output_padding[0]) if self.transpose else (0, 0)
        self.depthwise_upsample = not FP32_NORMALIZATION and self.transpose and source.groups == source.in_channels == source.out_channels and source.kernel_size == (3,) and source.stride == (2,)
        self.polyphase = self.transpose and self.groups == 1 and source.stride[0] > 2
        if self.polyphase:
            stride, kernel, padding = source.stride[0], source.kernel_size[0], source.padding[0]
            # y[stride*t+r] = sum_j x[j] * W[r+padding+stride*(t-j)].
            # This exact polyphase convolution avoids large-stride deconvolution.
            poly = torch.zeros(source.out_channels * stride, source.in_channels, 1, 3)
            original = source.weight.detach()
            for phase in range(stride):
                for neighbor in range(-1, 2):
                    k = phase + padding - neighbor * stride
                    if 0 <= k < kernel:
                        poly[phase::stride, :, 0, neighbor + 1] = original[:, :, k].T
            self.weight = nn.Parameter(poly)
            self.bias = nn.Parameter(source.bias.detach().repeat_interleave(stride)) if source.bias is not None else None
            self.phase_count, self.output_channels = stride, source.out_channels

    def forward(self, x):
        if self.depthwise_upsample:
            # Exact learned depthwise upsampling without grouped deconvolution.
            weight = self.weight[:, 0, 0, :]
            following = F.pad(x[..., 1:], (0, 1))
            even = x * weight[None, :, None, 1:2]
            odd = x * weight[None, :, None, 2:3] + following * weight[None, :, None, 0:1]
            if self.bias is not None:
                bias = self.bias[None, :, None, None]
                even, odd = even + bias, odd + bias
            return torch.stack([even, odd], dim=-1).flatten(-2)
        if self.polyphase:
            x = F.conv2d(x, self.weight, self.bias, padding=(0, 1))
            b, _, h, t = x.shape
            return x.reshape(b, self.output_channels, self.phase_count, h, t).permute(0, 1, 3, 4, 2).reshape(b, self.output_channels, h, t * self.phase_count)
        if self.transpose:
            return F.conv_transpose2d(x, self.weight, self.bias, self.stride, self.padding,
                                      self.output_padding, self.groups, self.dilation)
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class AdaIN(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.fc = copy.deepcopy(source.fc)
        self.eps = source.norm.eps
        self.fp32 = FP32_NORMALIZATION
        weight, bias = source.norm.weight, source.norm.bias
        self.register_buffer("weight", weight.detach().reshape(1, -1, 1, 1) if weight is not None else torch.ones(1, source.norm.num_features, 1, 1))
        self.register_buffer("bias", bias.detach().reshape(1, -1, 1, 1) if bias is not None else torch.zeros(1, source.norm.num_features, 1, 1))

    def forward(self, x, style, valid):
        dtype = x.dtype
        # Keep conditioning channels explicit through the projection and slice.
        # Linear -> chunk -> unsqueeze can lose the broadcast axes during Core
        # AI specialization (notably when channels equal the temporal capacity).
        gamma, beta = F.conv2d(style[:, :, None, None],
            self.fc.weight[:, :, None, None], self.fc.bias).chunk(2, dim=1)
        if self.fp32:
            x, valid = x.float(), valid.float()
            fraction = valid.mean(-1, keepdim=True)
            mean = (x * valid).mean(-1, keepdim=True) / fraction
            centered = (x - mean) * valid
            variance = centered.square().mean(-1, keepdim=True) / fraction
            normalized = centered * torch.rsqrt(variance + self.eps) * self.weight + self.bias
            gamma, beta = gamma.float(), beta.float()
            return (((1 + gamma) * normalized + beta) * valid).to(dtype)
        # Center on a representable sample before reducing. This retains small
        # variations around a large DC value without first rounding the mean.
        # Scale epsilon into the normal FP16 range; the scale cancels exactly.
        centered = (x - x[..., :1]) * valid
        bound = torch.amax(torch.abs(centered), dim=-1, keepdim=True).clamp(min=4)
        inverse_bound = 4 / bound
        centered = centered * (8 * inverse_bound)

        def average(value):
            # A flat mean over >16K samples can underflow its FP16 reciprocal.
            # Two bounded reductions avoid that, preserving full-utterance stats.
            width = value.shape[-1]
            padded = F.pad(value, (0, (-width) % 32))
            grid = padded.reshape(value.shape[0], value.shape[1], -1, 32)
            # Scale before summing: some accelerator reductions accumulate in
            # FP16, so sum-then-divide can overflow even for a finite mean.
            partial = (grid * (1 / 32)).sum(-1, keepdim=True)
            return (partial * (32 / padded.shape[-1])).sum(-2, keepdim=True)

        fraction = average(valid)
        mean = average(centered) / fraction
        centered = (centered - mean) * valid
        variance = average(centered.square()) / fraction
        epsilon = (self.eps * 64) * inverse_bound.square()
        normalized = centered * torch.rsqrt(variance + epsilon) * self.weight + self.bias
        return (((1 + gamma) * normalized + beta) * valid).to(dtype)


class Residual(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.norm1, self.norm2 = AdaIN(source.norm1), AdaIN(source.norm2)
        self.conv1, self.conv2 = Conv(source.conv1), Conv(source.conv2)
        self.upsample = source.upsample_type != "none"
        self.pool = Conv(source.pool) if self.upsample else nn.Identity()
        self.shortcut = Conv(source.conv1x1) if source.learned_sc else nn.Identity()

    def forward(self, x, style, valid, output_valid=None):
        output_valid = valid if output_valid is None else output_valid
        residual = self.norm1(x, style, valid)
        residual = self.pool(F.leaky_relu(residual, .2)) * output_valid
        residual = self.conv1(residual) * output_valid
        residual = self.conv2(F.leaky_relu(self.norm2(residual, style, output_valid), .2)) * output_valid
        if self.upsample:
            shortcut = F.interpolate(x, scale_factor=(1, 2), mode="nearest") if self.norm1.fp32 else torch.stack([x, x], dim=-1).flatten(-2)
        else: shortcut = x
        return (residual + self.shortcut(shortcut) * output_valid) * (2 ** -.5)


class SnakeResidual(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.convs1 = nn.ModuleList(Conv(x) for x in source.convs1)
        self.convs2 = nn.ModuleList(Conv(x) for x in source.convs2)
        self.norms1 = nn.ModuleList(AdaIN(x) for x in source.adain1)
        self.norms2 = nn.ModuleList(AdaIN(x) for x in source.adain2)
        self.alpha1 = nn.ParameterList(nn.Parameter(x.detach().reshape(1, -1, 1, 1)) for x in source.alpha1)
        self.alpha2 = nn.ParameterList(nn.Parameter(x.detach().reshape(1, -1, 1, 1)) for x in source.alpha2)

    def forward(self, x, style, valid):
        for c1, c2, n1, n2, a1, a2 in zip(self.convs1, self.convs2, self.norms1, self.norms2, self.alpha1, self.alpha2):
            y = n1(x, style, valid)
            y = (y + torch.sin(a1 * y).square() / a1) * valid
            y = c1(y) * valid
            y = n2(y, style, valid)
            y = (y + torch.sin(a2 * y).square() / a2) * valid
            x = x + c2(y) * valid
        return x



class Text(nn.Module):
    def __init__(self, source, token_capacity=128):
        super().__init__()
        self.encoder = copy.deepcopy(source.bert.encoder)
        self.embedding_norm = copy.deepcopy(source.bert.embeddings.LayerNorm)
        self.register_buffer('position', source.bert.embeddings.position_embeddings.weight[:token_capacity].detach().clone()[None])
        self.register_buffer('token_type', source.bert.embeddings.token_type_embeddings.weight[0].detach().clone()[None,None])
        self.project = copy.deepcopy(source.bert_encoder)
        self.convs = nn.ModuleList(Conv(block[0]) for block in source.text_encoder.cnn)
        self.norms = nn.ModuleList(copy.deepcopy(block[1]) for block in source.text_encoder.cnn)
        self.channels = source.text_encoder.embedding.embedding_dim

    def forward(self, embeddings, text_embedding, valid):
        embeddings = self.embedding_norm(embeddings + self.token_type + self.position)
        # Fixed positions/type zero are constants; a direct additive key mask
        # avoids integer gathers and boolean mask construction in the graph.
        attention_mask = (1 - valid[:, None, None, :]) * -65504
        hidden = self.encoder(embeddings, attention_mask=attention_mask)[0]
        bert = self.project(hidden).transpose(1, 2).unsqueeze(2)
        mask = valid[:, None, None, :].to(bert.dtype)
        text = text_embedding * mask
        for conv, norm in zip(self.convs, self.norms):
            text = conv(text)
            text = F.layer_norm(text.transpose(1, 3), (self.channels,), norm.gamma, norm.beta, norm.eps).transpose(1, 3)
            text = F.leaky_relu(text, .2) * mask
        return bert * mask, text


class Prosody(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.f0 = nn.ModuleList(Residual(x) for x in source.predictor.F0)
        self.noise = nn.ModuleList(Residual(x) for x in source.predictor.N)
        self.f0_projection = Conv(source.predictor.F0_proj)
        self.noise_projection = Conv(source.predictor.N_proj)

    def forward(self, shared, style, valid, valid2):
        f0 = self.f0[0](shared, style, valid)
        f0 = self.f0[1](f0, style, valid, valid2)
        f0 = self.f0_projection(self.f0[2](f0, style, valid2)) * valid2
        noise = self.noise[0](shared, style, valid)
        noise = self.noise[1](noise, style, valid, valid2)
        noise = self.noise_projection(self.noise[2](noise, style, valid2)) * valid2
        return f0, noise


class Acoustic(nn.Module):
    def __init__(self, source):
        super().__init__()
        decoder = source.decoder
        self.f0, self.noise = Conv(decoder.F0_conv), Conv(decoder.N_conv)
        self.encode = Residual(decoder.encode)
        self.residual = Conv(decoder.asr_res[0])
        self.blocks = nn.ModuleList(Residual(x) for x in decoder.decode)

    def forward(self, asr, f0, noise, style, valid, valid2):
        f0, noise = self.f0(f0) * valid, self.noise(noise) * valid
        x = self.encode(torch.cat([asr, f0, noise], 1), style, valid)
        residual = self.residual(asr) * valid
        for index, block in enumerate(self.blocks):
            x = block(torch.cat([x, residual, f0, noise], 1), style, valid,
                      valid2 if index == len(self.blocks) - 1 else valid)
        return x


class Vocoder(nn.Module):
    def __init__(self, source):
        super().__init__()
        generator = source.decoder.generator
        self.ups = nn.ModuleList(Conv(x) for x in generator.ups)
        self.noise_convs = nn.ModuleList(Conv(x) for x in generator.noise_convs)
        self.noise_blocks = nn.ModuleList(SnakeResidual(x) for x in generator.noise_res)
        self.blocks = nn.ModuleList(SnakeResidual(x) for x in generator.resblocks)
        self.post = Conv(generator.conv_post)
        self.kernels = generator.num_kernels

    def forward(self, latent, harmonics, style, valid20, valid120):
        x = latent
        for index in range(2):
            valid = valid20 if index == 0 else valid120
            source = self.noise_convs[index](harmonics)[..., :valid.shape[-1]] * valid
            source = self.noise_blocks[index](source, style, valid)
            x = self.ups[index](F.leaky_relu(x, .1))
            if index == 1:
                # Align the graph's long spectral interfaces to 64 bytes.
                right = valid.shape[-1] - x.shape[-1] - 1
                x = torch.cat([x[..., 1:2], x, torch.zeros_like(x[..., :right])], dim=-1)
            x = (x + source) * valid
            x = sum(self.blocks[index * self.kernels + j](x, style, valid)
                    for j in range(self.kernels)) / self.kernels
        return self.post(F.leaky_relu(x, .01)) * valid120
