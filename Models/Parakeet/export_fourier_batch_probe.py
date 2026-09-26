"""Compare conventional N batching and spatial H batching with Fourier attention.

Use --factor-relative to select the Fourier candidate. Omitting --spatial-batch
keeps lanes in N; passing it moves independent lanes into H. The existing
original-gather oracle and per-lane equivalence checks remain active.
"""
import inspect
import json
from pathlib import Path
import sys
import export_probe as harness
from fourier_attention import FourierAttention


OriginalComponent = harness.Component
component_signature = inspect.signature(OriginalComponent.__init__)


class FourierComponent(OriginalComponent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        bound = component_signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        options = bound.arguments
        if options['factor_relative']:
            source = options['model'].encoder.layers[0]
            self.block.attention = FourierAttention(source.self_attn,
                source.norm_self_att, options['capacity'])


if __name__ == '__main__':
    harness.Component = FourierComponent
    harness.main()
    output = Path(sys.argv[sys.argv.index('--output')+1])
    for path in output.glob('*/manifest.json'):
        value = json.loads(path.read_text())
        if not value.get('factor_relative'):
            continue
        value['relative_attention'] = 'fourier'
        shape = value['inputs']['hidden']['shape']
        lanes, n = shape[0]*shape[2], shape[-1]
        if path.parent.name.startswith(('attention-', 'block-')):
            # Original useful relative scores cost 2*S*S*d. The complete
            # finite Fourier representation costs 4*S*S*d+32*S**3 instead.
            value['authored_dense_flops'] = value['flops']+(2*n*n*1024+32*n**3)*lanes
            value['flops_scope'] = ('Useful original dense work; complete finite Fourier basis '
                'authored MACs reported separately. Neither count is compiler-executed work.')
        path.write_text(json.dumps(value, indent=2)+'\n')
