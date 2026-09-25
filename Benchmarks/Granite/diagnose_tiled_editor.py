"""Replay actual acoustic/draft embeddings through the split editor only."""
import argparse
import asyncio
from pathlib import Path
import numpy as np
import torch

from run_tiled import Runtime


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--hidden", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--layers", type=int, default=5)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    runtime = Runtime(args.model, args.checkpoint)
    await runtime.prepare(["attention"] + [f"editor_{i}" for i in range(args.layers)])
    hidden, times = await runtime.edit(np.load(args.hidden), args.output, args.layers)
    print("Final finite", np.isfinite(hidden).all(), "maximum magnitude", np.abs(hidden).max(), times, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        asyncio.run(main())
