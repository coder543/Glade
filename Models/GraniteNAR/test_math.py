"""Model-free checks for the numerically sensitive ANE transformations."""
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ane import Norm, GreedyHead, attention, EditorLayer, posterior_pool
from common import collapse, edit_slots


def test_scaled_rms_preserves_large_activations():
    torch.manual_seed(1)
    x = torch.randn(1, 2048, 1, 32)
    x[:, 19, :, ::2] = 8200
    source = SimpleNamespace(weight=nn.Parameter(torch.ones(2048)), variance_epsilon=1e-5)
    norm = Norm(source, rms=True)
    expected = x * torch.rsqrt((x * x).mean(1, keepdim=True) + 1e-5)
    torch.testing.assert_close(norm(x), expected, rtol=2e-6, atol=2e-6)
    actual = norm.half()(x.half()).float()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0.003, atol=0.003)


def test_bidirectional_attention_and_padding():
    torch.manual_seed(2)
    q, k, v = [torch.randn(1, 8, 1, 32) for _ in range(3)]
    mask = torch.zeros(1, 32, 1, 32)
    mask[:, 19:] = -40000
    actual = attention(q, k, v, 0.125, mask, prescale=True)
    expected = F.scaled_dot_product_attention(q.permute(0, 2, 3, 1), k.permute(0, 2, 3, 1),
                                              v.permute(0, 2, 3, 1),
                                              attn_mask=mask.permute(0, 2, 3, 1), scale=0.125)
    torch.testing.assert_close(actual.permute(0, 2, 3, 1), expected)
    # Masked keys cannot affect any valid query, including earlier queries.
    k[:, :, :, 19:] = 100
    v[:, :, :, 19:] = 100
    torch.testing.assert_close(attention(q, k, v, 0.125, mask, prescale=True), actual)


def test_partitioned_head_exact_indices_and_ties():
    source = nn.Linear(4, 4097, bias=True)
    with torch.no_grad():
        source.weight.zero_()
        source.bias.zero_()
        source.weight[2047, 0] = 10
        source.weight[4096, 1] = 10
        source.weight[0, 2] = source.weight[2048, 2] = 10
    head = GreedyHead(source).half()
    x = torch.eye(4, dtype=torch.float16).reshape(1, 4, 1, 4)
    scores, indices = head(x)
    partition = scores.argmax(1, keepdim=True)
    result = torch.gather(indices, 1, partition).to(torch.int32) + partition * 2048
    assert result.flatten().tolist() == [2047, 4096, 0, 0]


def test_ctc_blank_separates_repeated_tokens_and_empty_slots():
    assert collapse([9, 9, 0, 9, 0, 0, 8], blank=0) == [9, 9, 8]
    np.testing.assert_array_equal(edit_slots([], blank=0), np.zeros(8, dtype=np.int32))
    assert edit_slots([7, 8], blank=0, minimum=1).tolist() == [0, 7, 0, 8, 0]


def test_last_editor_layer_rescaling_preserves_math():
    torch.manual_seed(3)
    norm = SimpleNamespace(weight=nn.Parameter(torch.ones(8)), variance_epsilon=1e-5)
    source = SimpleNamespace(
        input_layernorm=norm, post_attention_layernorm=norm, residual_multiplier=0.22,
        self_attn=SimpleNamespace(q_proj=nn.Linear(8, 8), k_proj=nn.Linear(8, 8),
                                 v_proj=nn.Linear(8, 8), o_proj=nn.Linear(8, 8),
                                 head_dim=4, num_key_value_groups=1, scaling=0.25, layer_idx=38),
        mlp=SimpleNamespace(gate_proj=nn.Linear(8, 16), up_proj=nn.Linear(8, 16), down_proj=nn.Linear(16, 8)))
    original = EditorLayer(source)
    source.self_attn.layer_idx = 39
    rescaled = EditorLayer(source)
    inputs = (torch.randn(1, 8, 1, 32), torch.ones(1, 4, 1, 32),
              torch.zeros(1, 4, 1, 32), torch.zeros(1, 32, 1, 32))
    torch.testing.assert_close(rescaled(*inputs), original(*inputs), atol=5e-7, rtol=2e-6)
    from copy import deepcopy
    from tiled import stabilize_editor
    split = stabilize_editor(deepcopy(original))
    torch.testing.assert_close(split(*inputs), original(*inputs), atol=5e-7, rtol=2e-6)


def test_posterior_pool_preserves_epsilon_and_silent_windows():
    hidden = torch.arange(24, dtype=torch.float32).reshape(1, 3, 1, 8) / 24
    importance = torch.tensor([0., 0., 0., 0., 1e-5, 2e-5, 4e-5, 0.]).reshape(1, 1, 1, 8)
    weights = importance.reshape(1, 1, 2, 4)
    expected = (hidden.reshape(1, 3, 2, 4) * (weights / (weights.sum(-1, keepdim=True) + 1e-8))).sum(-1).unsqueeze(2)
    torch.testing.assert_close(posterior_pool(hidden, importance, 4), expected)
    actual = posterior_pool(hidden.half(), importance.half(), 4).float()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0.002, atol=0.001)
    assert torch.equal(actual[..., :1], torch.zeros_like(actual[..., :1]))


def test_key_tiles_preserve_full_bidirectional_attention():
    from tiled import AttentionTile, merge_attention
    torch.manual_seed(42)
    query = torch.randn(1, 2048, 1, 5) / 128
    key, value = [torch.randn(1, 512, 1, 13) for _ in range(2)]
    expected = F.scaled_dot_product_attention(
        query.reshape(1, 16, 128, 5).transpose(-1, -2),
        key.reshape(1, 4, 128, 13).transpose(-1, -2),
        value.reshape(1, 4, 128, 13).transpose(-1, -2), scale=1, enable_gqa=True)
    expected = expected.transpose(-1, -2).reshape(1, 2048, 1, 5)
    module = AttentionTile()
    merged = None
    for left in range(0, 13, 4):
        count = min(4, 13 - left)
        mask = torch.zeros(1, 4, 1, 1)
        mask[:, count:] = -40000
        result = module(query, F.pad(key[..., left:left + count], (0, 4 - count)),
                        F.pad(value[..., left:left + count], (0, 4 - count)), mask)
        merged = result if merged is None else merge_attention(*merged, *result)
    torch.testing.assert_close(merged[0], expected, atol=2e-7, rtol=2e-6)
    # The final key tile changes even the first query, preserving future context.
    changed = value.clone()
    changed[..., -1] += 20
    output, _, _ = module(query, key, changed, torch.zeros(1, 13, 1, 1))
    assert (output[..., 0] - expected[..., 0]).abs().max() > 1


def test_encoder_halos_preserve_cross_tile_convolution_at_every_layer():
    from ane import ConformerBlock
    torch.manual_seed(61)
    d, context, width = 8, 4, 12
    def source():
        def ff():
            return SimpleNamespace(pre_norm=nn.LayerNorm(d), up_proj=nn.Linear(d, 2*d), down_proj=nn.Linear(2*d, d))
        return SimpleNamespace(ff1=ff(), ff2=ff(), post_norm=nn.LayerNorm(d),
            attn=SimpleNamespace(pre_norm=nn.LayerNorm(d), to_q=nn.Linear(d, d), to_kv=nn.Linear(d, 2*d),
                to_out=nn.Linear(d, d), context_size=context, dim_head=4, scale=0.5,
                max_pos_emb=8, rel_pos_emb=nn.Embedding(16, 4)),
            conv=SimpleNamespace(norm=nn.LayerNorm(d), up_conv=nn.Conv1d(d, 2*d, 1),
                depth_conv=SimpleNamespace(conv=nn.Conv1d(d, d, 3, groups=d), padding=(1,)),
                down_conv=nn.Conv1d(d, d, 1), batch_norm=nn.BatchNorm1d(d)))
    actual_length, padded_length = 17, 20
    valid = (torch.arange(padded_length) < actual_length).float().reshape(1, 1, 1, -1)
    hidden = torch.randn(1, d, 1, padded_length) * valid
    reference = hidden.clone()
    for _ in range(3):
        block = ConformerBlock(source()).eval()
        mask = ((1-valid.reshape(-1, context, 1, 1)) * -40000).expand(-1, -1, 1, context)
        reference = block(reference, mask, valid)
        pieces = []
        for start in range(0, padded_length, context):
            positions = torch.arange(start-context, start-context+width)
            tile_valid = ((positions >= 0) & (positions < actual_length)).float().reshape(1, 1, 1, width)
            tile_hidden = torch.zeros(1, d, 1, width)
            left, right = max(0, start-context), min(padded_length, start-context+width)
            tile_hidden[..., left-start+context:right-start+context] = hidden[..., left:right]
            tile_mask = ((1-tile_valid.reshape(-1, context, 1, 1)) * -40000).expand(-1, -1, 1, context)
            pieces.append(block(tile_hidden, tile_mask, tile_valid)[..., context:2*context])
        hidden = torch.cat(pieces, dim=-1)
        torch.testing.assert_close(hidden, reference, rtol=2e-6, atol=2e-6)
