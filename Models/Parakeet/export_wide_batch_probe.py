"""Use the existing validated probe harness with width-flattened pointwise ops.

Example: --frames192 --batch1 2 4 --spatial-batch --factor-relative
"""
import inspect
import json
from pathlib import Path
import sys
import export_probe as harness
from wide_batch import WideBlock


OriginalComponent = harness.Component
component_signature = inspect.signature(OriginalComponent.__init__)


class WideComponent(OriginalComponent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        bound = component_signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        options = bound.arguments
        if options['factor_relative']:
            self.block = WideBlock(options['model'].encoder.layers[0], options['capacity'])


if __name__ == '__main__':
    # Only the factored candidate changes. The harness's original-gather oracle
    # and its per-lane FP32 equivalence checks remain intact.
    harness.Component = WideComponent
    harness.main()
    output = Path(sys.argv[sys.argv.index('--output')+1])
    for path in output.glob('*/manifest.json'):
        value = json.loads(path.read_text())
        value['wide_spatial_projections'] = bool(value.get('factor_relative'))
        path.write_text(json.dumps(value, indent=2)+'\n')
