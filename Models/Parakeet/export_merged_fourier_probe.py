"""Export merged Fourier scoring; optional --fused-qkv / --separate-scores."""
import json
from pathlib import Path
import sys
import export_algebra_probe as harness
from merged_fourier_attention import MergedFourierAttention


OriginalProbe = harness.Probe
fused_qkv = '--fused-qkv' in sys.argv
merge_scores = '--separate-scores' not in sys.argv


class MergedFourierProbe(OriginalProbe):
    def __init__(self, source, capacity, part, **options):
        assert not any(options.values()), 'Keep this scoring probe isolated from other algebra variants'
        super().__init__(source, capacity, part, **options)
        self.block.attention = MergedFourierAttention(source.self_attn,
            source.norm_self_att, capacity, fused_qkv=fused_qkv, merge_scores=merge_scores)


if __name__ == '__main__':
    for flag in ('--fused-qkv', '--separate-scores'):
        if flag in sys.argv:
            sys.argv.remove(flag)
    harness.Probe = MergedFourierProbe
    harness.main()
    output = Path(sys.argv[sys.argv.index('--output')+1])
    for path in output.glob('*/manifest.json'):
        value = json.loads(path.read_text())
        capacity = value['inputs']['hidden']['shape'][-1]
        value['relative_basis'] = dict(kind='full finite real DFT',
            period=2*capacity-1, channels=2*capacity, truncated_frequencies=0)
        value['merged_content_relative_scores'] = merge_scores
        value['fused_qkv'] = fused_qkv
        value['scoring_matmul_channels'] = 128+2*capacity if merge_scores else 128
        path.write_text(json.dumps(value, indent=2)+'\n')
