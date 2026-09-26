"""Head-local Fourier attention, default FP16 input-sliced output projections.

--head-output-w8 additionally quantizes each sliced matrix independently; this
changes per-row scales and requires separate accuracy validation.
"""
import json
from pathlib import Path
import sys
from torch import nn
import export_algebra_probe as harness
from head_local_fourier import HeadLocalFourierAttention
from fourier_attention import FourierAttention


OriginalProbe = harness.Probe
head_output_fp16 = '--head-output-w8' not in sys.argv
global_output_control = '--global-output-control' in sys.argv


class HeadLocalProbe(OriginalProbe):
    def __init__(self, source, capacity, part, **options):
        assert not any(options.values()), 'Keep the head-local probe isolated from other algebra variants'
        super().__init__(source, capacity, part, **options)
        if global_output_control:
            self.block.attention = FourierAttention(source.self_attn, source.norm_self_att, capacity)
            self.block.attention.out.keep_fp16 = head_output_fp16
        else:
            self.block.attention = HeadLocalFourierAttention(source.self_attn, source.norm_self_att,
                capacity, head_output_fp16=head_output_fp16)


def compress(module, inputs, precision):
    if precision == 'fp16':
        return module.half().eval()
    from coreai_opt.quantization import Quantizer, QuantizerConfig, ModuleQuantizerConfig
    config = QuantizerConfig(global_config=None)
    config.set_module_type(nn.Conv2d, ModuleQuantizerConfig.presets.w8(axis=0))
    for name, child in module.named_modules():
        if isinstance(child, nn.Conv2d) and ('.relative' in name or name.endswith('.conv.down')
                or getattr(child, 'keep_fp16', False)):
            config.set_module_name(name, None)
    quantizer = Quantizer(module, config)
    quantizer.prepare(tuple(inputs.values())).half()
    return quantizer.finalize().half()


if __name__ == '__main__':
    for flag in ('--head-output-w8', '--global-output-control'):
        if flag in sys.argv:
            sys.argv.remove(flag)
    harness.Probe = HeadLocalProbe
    harness.compress = compress
    harness.main()
    output = Path(sys.argv[sys.argv.index('--output')+1])
    for path in output.glob('*/manifest.json'):
        value = json.loads(path.read_text())
        capacity = value['inputs']['hidden']['shape'][-1]
        value['relative_basis'] = dict(kind='full finite real DFT',
            period=2*capacity-1, channels=2*capacity, truncated_frequencies=0)
        value['head_local_projection'] = not global_output_control
        value['head_output_precision'] = 'fp16' if head_output_fp16 else 'w8'
        value['output_accumulation'] = ('one global output matrix' if global_output_control else
            'ordered sum of eight full-width head contributions')
        value['precision_caveat'] = ('FP16 output slices remove the original output projection quantization.'
            if head_output_fp16 else 'Independent W8 input-column slices change per-output-row quantization scales.')
        path.write_text(json.dumps(value, indent=2)+'\n')
