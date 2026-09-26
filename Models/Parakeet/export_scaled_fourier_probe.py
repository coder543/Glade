"""Use --scale-query and/or --fold-relative-bias on the exact Fourier basis."""
import json
from pathlib import Path
import sys
import export_algebra_probe as harness
from scaled_fourier_attention import ScaledFourierAttention


OriginalProbe = harness.Probe


class ScaledFourierProbe(OriginalProbe):
    def __init__(self, source, capacity, part, **options):
        assert not any(value for key, value in options.items()
            if key not in ('scale_query', 'fold_relative_bias')), 'Keep this attention probe isolated'
        super().__init__(source, capacity, part, **options)
        self.block.attention = ScaledFourierAttention(source.self_attn, source.norm_self_att,
            capacity, scale_query=options['scale_query'], fold_relative_bias=options['fold_relative_bias'])


if __name__ == '__main__':
    harness.Probe = ScaledFourierProbe
    harness.main()
    output = Path(sys.argv[sys.argv.index('--output')+1])
    for path in output.glob('*/manifest.json'):
        value = json.loads(path.read_text())
        capacity = value['inputs']['hidden']['shape'][-1]
        value['relative_basis'] = dict(kind='full finite real DFT',
            period=2*capacity-1, channels=2*capacity, truncated_frequencies=0)
        path.write_text(json.dumps(value, indent=2)+'\n')
