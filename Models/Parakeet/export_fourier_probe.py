"""Validated finite-DFT relative-attention probe using the algebra harness.

Run with --parts attention block --frames192. No algebra experiment flags
are needed. The compiled result is compared to original gather-path FP32 data.
"""
import json
from pathlib import Path
import sys
import export_algebra_probe as harness
from fourier_attention import FourierAttention


OriginalProbe = harness.Probe


class FourierProbe(OriginalProbe):
    def __init__(self, source, capacity, part, **options):
        assert not any(options.values()), 'Keep this exact-basis probe isolated from other variants'
        super().__init__(source, capacity, part, **options)
        self.block.attention = FourierAttention(source.self_attn, source.norm_self_att, capacity)


if __name__ == '__main__':
    harness.Probe = FourierProbe
    harness.main()
    output = Path(sys.argv[sys.argv.index('--output')+1])
    for path in output.glob('*/manifest.json'):
        value = json.loads(path.read_text())
        capacity = value['inputs']['hidden']['shape'][-1]
        value['relative_basis'] = dict(kind='full finite real DFT',
            period=2*capacity-1, channels=2*capacity, truncated_frequencies=0,
            retains_every_original_relative_offset=True)
        path.write_text(json.dumps(value, indent=2)+'\n')
