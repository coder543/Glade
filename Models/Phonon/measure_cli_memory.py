"""Run the unmodified publisher CLI with public memory counters in the same process."""
import argparse
import json
from pathlib import Path
import sys
import time

import mlx.core as mx
from memory_mlx import MemorySampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memory-library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('provide the fermion arguments after --')
    sampler = MemorySampler(args.memory_library)
    sampler.set_phase('publisher_cli')
    from fermion.cli import main as publisher_main
    sys.argv = ['fermion', *command]
    try:
        status = publisher_main()
    except SystemExit as error:
        status = error.code
        if status not in (None, 0):
            raise
    mx.synchronize()
    sampler.set_phase('after_cli')
    time.sleep(0.08)
    # This happens only after the CLI has finished all of its timed work.
    sampler.set_phase('after_cli_cache_release')
    mx.clear_cache()
    time.sleep(0.08)
    memory = sampler.finish()
    args.output.write_text(json.dumps(dict(command=['fermion', *command],
        exit_status=status or 0, memory=memory), indent=2)+'\n')
    if status:
        raise SystemExit(status)


if __name__ == '__main__':
    main()
