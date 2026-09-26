"""Measure repeated attention calls with and without an autorelease scope."""
import argparse
import asyncio
import gc
from pathlib import Path
import numpy as np
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind
from memory import autorelease_pool, usage
import model_imports  # Locate model authoring from a standalone benchmark invocation.
from common import save_json


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--asset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--readback", choices=["dlpack", "buffer", "none"], default="dlpack")
    p.add_argument("--collect", action="store_true")
    args = p.parse_args()
    model = await AIModel.load(args.asset, specialization_options=SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()))
    fn = model.load_function("main")
    shapes = dict(query=(1,2048,1,1024), key=(1,512,1,512), value=(1,512,1,512), mask=(1,512,1,1))
    arrays = {name:NDArray(np.zeros(shape,dtype=np.float16)) for name,shape in shapes.items()}
    records = []
    def read(value):
        if args.readback == "none":
            return None
        if args.readback == "dlpack":
            return value.numpy().copy()
        return np.frombuffer(memoryview(value._tensor).tobytes(), dtype=np.float16).reshape(value.shape)
    for scoped in [False, True]:
        for index in range(201):
            if scoped:
                with autorelease_pool():
                    result = await fn(arrays)
                    value = read(result["output"])
                    del result, value
            else:
                result = await fn(arrays)
                value = read(result["output"])
                del result, value
            if index % 25 == 0:
                if args.collect:
                    gc.collect()
                record = dict(readback=args.readback, scoped=scoped, iteration=index, **usage())
                records.append(record)
                print(record, flush=True)
                if record["footprint_bytes"] > 3_000_000_000:
                    raise RuntimeError("Stopping memory probe at 3 GB")
    save_json(args.output, records)


if __name__ == "__main__":
    asyncio.run(main())
