"""Per-head Fourier SDPA through real block chains; no shipping defaults change.

Default candidate layouts are N only. Example: --blocks 4 --batch 1 --layouts n.
The underlying chain harness preserves its independent original-gather oracle.
"""
import json
from pathlib import Path
import sys
import export_block_chain_probe as harness
from head_sdpa import PerHeadSDPAFourierAttention


OriginalChain = harness.Chain
OriginalConverter = harness.TorchConverter


class HeadSDPAChain(OriginalChain):
    expected_sdpa_nodes = 0

    def __init__(self, sources, capacity, lanes, layout, fourier=True):
        super().__init__(sources, capacity, lanes, layout, fourier=fourier)
        if fourier:
            assert layout in ('n', 'h'), 'Per-head SDPA probe supports N/H layouts; use --layouts n.'
            for block, source in zip(self.blocks, sources):
                block.attention = PerHeadSDPAFourierAttention(source.self_attn,
                    source.norm_self_att, capacity)
            HeadSDPAChain.expected_sdpa_nodes = 8*len(sources)


class VerifiedSDPAConverter(OriginalConverter):
    def add_exported_program(self, exported_program, *args, **kwargs):
        count = sum('scaled_dot_product_attention' in str(node.target)
            for node in exported_program.graph.nodes)
        assert count == HeadSDPAChain.expected_sdpa_nodes, (count, HeadSDPAChain.expected_sdpa_nodes)
        print('Preserved native SDPA nodes:', count, flush=True)
        return super().add_exported_program(exported_program, *args, **kwargs)


if __name__ == '__main__':
    if '--layouts' not in sys.argv:
        sys.argv.extend(['--layouts', 'n'])
    harness.Chain = HeadSDPAChain
    harness.TorchConverter = VerifiedSDPAConverter
    harness.main()
    output = Path(sys.argv[sys.argv.index('--output')+1])
    for path in output.glob('*/manifest.json'):
        value = json.loads(path.read_text())
        value['attention_implementation'] = 'Eight separate public native SDPA composites per block.'
        value['native_sdpa'] = True
        value['sdpa_nodes'] = 8*len(value['block_indices'])
        value['sdpa_mask'] = 'Full query-dependent Fourier relative bias and all original valid keys.'
        path.write_text(json.dumps(value, indent=2)+'\n')
