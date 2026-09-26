"""Make a one-shape specialization control from an existing source bundle.

Removes unused entry points through Core AI's authoring representation. The
retained graph is neither re-exported nor requantized. Native output, placement,
and first/cached preparation still require independent device measurements.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from coreai.authoring import AIModelAsset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames', type=int, required=True)
    a = p.parse_args()
    metadata = json.loads((a.source/'metadata.json').read_text())
    assert metadata['format'] == 'granite-turboctc-coreai-v1'
    assert a.frames in metadata['frame_buckets']
    capacities = metadata['frame_buckets']
    entry = f'frames_{a.frames}'
    a.output.mkdir(parents=True, exist_ok=False)
    records = []
    for stage in range(len(metadata['stage_boundaries'])-1):
        name = f'stage_{stage}.aimodel'
        source = a.source/name
        asset = AIModelAsset.load(source)
        summary = asset.summary(include_statistics=False)
        assert set(summary.function_names) == {f'frames_{c}' for c in capacities}
        program = asset.program
        retained = program.get_graph(entry)
        assert retained is not None
        # This textual digest checks graph structure and resource references.
        # Large constants are elided; it is not a standalone weight checksum.
        def graph_digest():
            ir = retained.operation.get_asm(large_elements_limit=16, use_local_scope=True)
            return hashlib.sha256(ir.encode()).hexdigest()
        before = graph_digest()
        for capacity in capacities:
            if capacity != a.frames:
                graph = program.get_graph(f'frames_{capacity}')
                assert graph is not None
                graph.operation.erase()
        assert graph_digest() == before
        result = program.save_asset(a.output/name, metadata=asset.metadata)
        after = result.summary(include_statistics=False)
        assert after.function_names == [entry]
        assert after.function_inputs(entry) == summary.function_inputs(entry)
        assert after.function_outputs(entry) == summary.function_outputs(entry)
        records.append(dict(asset=name, retained_entry=entry, retained_graph_digest=before,
            source_hash=(source/'main.hash').read_bytes().hex(),
            output_hash=(a.output/name/'main.hash').read_bytes().hex(),
            source_bytes=(source/'main.mlirb').stat().st_size,
            output_bytes=(a.output/name/'main.mlirb').stat().st_size))
        print(json.dumps(records[-1]), flush=True)
    metadata['frame_buckets'] = [a.frames]
    (a.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    shutil.copy2(a.source/'tokenizer.json', a.output/'tokenizer.json')
    if (a.source/'LICENSE').exists():
        shutil.copy2(a.source/'LICENSE', a.output/'LICENSE')
    (a.output/'shape-selection.json').write_text(json.dumps(dict(
        source_frame_buckets=capacities, frame_buckets=[a.frames], assets=records,
        note='Graph selection only. Does not establish native parity, ANE placement or cold-cache status.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
