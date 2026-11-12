"""Export one fixed-shape Core AI encoder step with bounded per-layer history."""
import argparse
import importlib.util
from pathlib import Path
import sys
import torch
from coreai_torch import TorchConverter, get_decomp_table
from encoder import EncoderStep, HISTORY, masks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); torch.set_num_threads(2)
    assert not a.output.exists(), 'Use a fresh output asset'
    spec = importlib.util.spec_from_file_location('earlybird_checkpoint', a.checkpoint / 'earlybird.py')
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    graph = EncoderStep(module._unpack(a.checkpoint / 'earlybird.safetensors')).eval().half()
    args = dict(new=torch.zeros(1, 320, 1, 7, dtype=torch.float16),
                history=torch.zeros(1, 320, 1, sum(HISTORY), dtype=torch.float16), masks=masks(100).half())
    exported = torch.export.export(graph, tuple(args.values())).run_decompositions(get_decomp_table())
    converter = TorchConverter()
    converter.add_exported_program(exported, entrypoint_name='main', input_names=list(args), output_names=['hidden'])
    program = converter.to_coreai(); program.optimize(); program.save_asset(a.output)
    print('Exported bounded streaming encoder:', a.output, flush=True)


if __name__ == '__main__':
    main()
