"""Run the exported NAR pipeline and retain numerical/timing evidence."""
import argparse
import asyncio
import gc
import json
from pathlib import Path
import resource
import time

import numpy as np
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind
from tokenizers import Tokenizer


def collapse(ids, blank):
    result, previous = [], None
    for value in ids:
        value = int(value)
        if value != previous and value != blank:
            result.append(value)
        previous = value
    return result


def bc1s(value):
    return np.ascontiguousarray(value.transpose(0, 2, 1)[:, :, None, :], dtype=np.float16)


def psnr(actual, expected):
    error = np.mean((actual.astype(np.float64) - expected.astype(np.float64)) ** 2)
    return float("inf") if error == 0 else float(10 * np.log10(np.max(expected.astype(np.float64) ** 2) / error))


class Runner:
    def __init__(self, bundle, repeats):
        self.bundle, self.repeats = bundle, repeats
        self.metrics = {}
        self.options = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())

    async def load(self, name):
        start = time.perf_counter()
        model = await AIModel.load(self.bundle / (name + ".aimodel"), specialization_options=self.options)
        fn = model.load_function("main")
        self.metrics[name] = dict(load_seconds=time.perf_counter() - start, calls=[])
        print("Loaded", name, self.metrics[name]["load_seconds"], flush=True)
        return fn

    async def call(self, name, fn, inputs):
        arrays = {key: NDArray(np.ascontiguousarray(value)) for key, value in inputs.items()}
        durations = []
        for i in range(self.repeats + 1):
            start = time.perf_counter()
            outputs = await fn(arrays)
            # Materialize inside the timing boundary: no deferred device work.
            result = {key: value.numpy() for key, value in outputs.items()}
            if any(not np.isfinite(value).all() for value in result.values()):
                raise RuntimeError(f"Nonfinite output in {name}")
            elapsed = time.perf_counter() - start
            if i:
                durations.append(elapsed)
        self.metrics[name]["calls"].append(durations)
        return result

    async def stage(self, name, inputs):
        fn = await self.load(name)
        result = await self.call(name, fn, inputs)
        print("Ran", name, self.metrics[name]["calls"][-1], flush=True)
        del fn
        gc.collect()
        return result

    async def head(self, name, hidden):
        fn = await self.load(name)
        ids = []
        for start in range(0, hidden.shape[-1], 32):
            part = hidden[..., start:start + 32]
            padded = np.pad(part, [(0, 0), (0, 0), (0, 0), (0, 32 - part.shape[-1])])
            result = await self.call(name, fn, dict(hidden=padded))
            scores, indices = result["scores"][0, :, 0], result["indices"][0, :, 0]
            partition = scores.argmax(axis=0)
            winning = indices[partition, np.arange(32)].astype(np.int32) + partition * 2048
            ids.extend(winning[:part.shape[-1]].tolist())
        del fn
        gc.collect()
        return ids


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.bundle / "metadata.json").read_text())
    reference = json.loads((args.reference / "reference.json").read_text())
    config = metadata["config"]
    features = np.load(args.reference / "features.npy")
    frames, capacity = features.shape[1], metadata["encoder_frames"]
    if frames > capacity:
        raise ValueError("Fixture exceeds the encoder capacity")
    valid = (np.arange(capacity) < frames).astype(np.float16).reshape(1, 1, 1, -1)
    mask = np.broadcast_to((1 - valid.reshape(-1, 200, 1, 1)) * -40000,
                           (capacity // 200, 200, 1, 200)).copy()
    features = np.pad(bc1s(features), [(0, 0), (0, 0), (0, 0), (0, capacity - frames)])
    runner = Runner(args.bundle, args.repeats)
    started = time.perf_counter()
    outputs = await runner.stage("encoder", dict(features=features, attention_mask=mask, valid=valid))
    multi, pooled = outputs["multi"], outputs["pooled"]
    quality = dict(encoder_multi_psnr=psnr(multi[..., :frames], bc1s(np.load(args.reference / "encoder_multi.npy"))))
    print("Encoder quality", quality, flush=True)
    ids = await runner.head("ctc_head", pooled[..., :(frames + 3) // 4])
    ctc = collapse(ids, config["blank_token_id"])
    audio = (await runner.stage("projector", dict(multi=multi, valid=valid)))["output"]
    audio = audio[..., :frames // config["projector_config"]["downsample_rate"]]
    quality["projector_psnr"] = psnr(audio, bc1s(np.load(args.reference / "audio_embeddings.npy")))
    slots = np.full(max(2 * len(ctc) + 1, config["min_edit_sequence_length"]), config["blank_token_id"], dtype=np.int32)
    slots[1:2 * len(ctc):2] = ctc
    tc = config["text_config"]
    embedding = np.memmap(args.bundle / "embeddings.f16", dtype=np.float16, mode="r",
                          shape=(tc["vocab_size"], tc["hidden_size"]))
    text = bc1s(embedding[slots][None]) * tc["embedding_multiplier"]
    hidden = np.concatenate([audio, text], axis=-1)
    length, capacity = hidden.shape[-1], metadata["editor_positions"]
    if length > capacity:
        raise ValueError(f"Editor requires {length} positions; export a larger shape (capacity is {capacity})")
    hidden = np.pad(hidden, [(0, 0), (0, 0), (0, 0), (0, capacity - length)])
    dim = tc["hidden_size"] // tc["num_attention_heads"]
    theta = tc["rope_parameters"]["rope_theta"]
    freqs = np.arange(capacity, dtype=np.float32)[:, None] / (theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    freqs = np.concatenate([freqs, freqs], axis=1)[None]
    cos, sin = bc1s(np.cos(freqs)), bc1s(np.sin(freqs))
    mask = np.broadcast_to(np.where(np.arange(capacity) < length, 0, -40000).astype(np.float16)[None, :, None, None],
                           (1, capacity, 1, capacity)).copy()
    for start in range(0, tc["num_hidden_layers"], 8):
        np.save(args.output / f"editor_{start}_input.npy", hidden)
        hidden = (await runner.stage(f"editor_{start}", dict(hidden=hidden, cos=cos, sin=sin, mask=mask)))["output"]
        if ctc == reference["ctc_tokens"]:
            quality[f"editor_{start + 8}_psnr"] = psnr(hidden[..., :length], bc1s(np.load(args.reference / f"editor_{start + 8}.npy")))
    ids = await runner.head("editor_head", hidden[..., audio.shape[-1]:length])
    tokens = collapse(ids, config["blank_token_id"])
    tokenizer = Tokenizer.from_file(str(args.bundle / "tokenizer.json"))
    stage_seconds = {name: sum(float(np.median(call)) for call in value["calls"])
                     for name, value in runner.metrics.items()}
    report = dict(bundle=str(args.bundle), revision=metadata["revision"], reference=reference,
                  text=tokenizer.decode(tokens), draft=tokenizer.decode(ctc), ctc_tokens=ctc, editor_ids=ids,
                  exact_reference_tokens=ids == reference["editor_ids"], quality=quality,
                  stages=runner.metrics, stage_median_seconds=stage_seconds,
                  sum_stage_medians_seconds=sum(stage_seconds.values()),
                  wall_seconds=time.perf_counter() - started,
                  peak_resident_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
