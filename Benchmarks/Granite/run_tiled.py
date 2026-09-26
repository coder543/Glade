"""Experimental long-recording Core AI runtime, with no context segmentation.

This harness keeps orchestration in Python to validate the execution strategy
before moving it into the native package. All large projections and attention
products use Core AI with ANE preference; placement needs a separate trace.
"""
import argparse
import asyncio
import gc
import json
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

import numpy as np
import soundfile as sf
import torch
from tokenizers import Tokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind

import model_imports  # Locate model authoring from a standalone benchmark invocation.
from common import collapse, edit_slots, save_json
from memory import usage


def tile(values, start, width):
    """Channels-first tile with zero padding beyond the recording boundary."""
    result = np.zeros((1, values.shape[1], 1, width), dtype=np.float16)
    left, right = max(start, 0), min(start + width, values.shape[-1])
    if right > left:
        result[..., left - start:right - start] = values[..., left:right]
    return result


def array(value):
    return NDArray(np.ascontiguousarray(value, dtype=np.float16))


def read(result, name):
    value = result[name]
    # Gather possibly strided output into owned bytes. Both this path and
    # DLPack showed retained buffers in the beta Python runtime; investigate
    # lifetime separately before using this harness for long recordings.
    data = memoryview(value._tensor).tobytes()
    return np.frombuffer(data, dtype=np.float16).reshape(value.shape)


async def load_model(path, options):
    for attempt in range(2):
        try:
            model = await AIModel.load(path, specialization_options=options)
            return model, {name: model.load_function(name) for name in model.function_names}
        except RuntimeError:
            if attempt:
                raise
            # Diagnostic harness only: the Python bindings do not expose the
            # public Swift AIModelCache API. Remove only this exact asset's
            # stale entry in this Python executable's current-OS cache.
            build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
            executable = Path(sys.executable).resolve().name.replace(".", "-")
            key = (path / "main.hash").read_bytes().hex()
            cache = Path.home() / "Library/Caches/coreai-cache" / build / executable / key
            print("Rebuilding stale specialization", path.name, str(cache), flush=True)
            if cache.is_dir():
                shutil.rmtree(cache)


class Runtime:
    def __init__(self, bundle, checkpoint):
        self.bundle = bundle
        self.metadata = json.loads((bundle / "metadata.json").read_text())
        self.config = self.metadata["config"]
        assert self.metadata["layout"] == "tiled-v1"
        self.functions = {}
        self.memory_samples = []
        extractor_cls = get_class_from_dynamic_module(
            "feature_extraction_granite_speech_nar.GraniteSpeechNarFeatureExtractor", str(checkpoint))
        self.extractor = extractor_cls()
        self.tokenizer = Tokenizer.from_file(str(bundle / "tokenizer.json"))
        self.embeddings = np.memmap(bundle / "embeddings.f16", mode="r", dtype=np.float16, shape=(100352, 2048))

    def check_memory(self, phase):
        sample = dict(phase=phase, **usage())
        self.memory_samples.append(sample)
        if sample["footprint_bytes"] > 4 * 1024**3 or sample["local_free_bytes"] < 4 * 1024**3:
            save_json(self.bundle.parent / "tiled-memory-stop.json", self.memory_samples)
            raise RuntimeError("Stopping benchmark: client footprint exceeded 4 GiB or local free space fell below 4 GiB")
        return round(sample["footprint_bytes"] / 1e9, 3)

    async def prepare(self, paths=None):
        if paths is None:
            paths = [f"encoder_{i}" for i in range(16)] + ["ctc_head", "projector", "attention"]
            paths += [f"editor_{i}" for i in range(40)] + ["editor_head"]
        options = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
        for name in paths:
            start = time.perf_counter()
            path = self.bundle / (name + ".aimodel")
            model, functions = await load_model(path, options)
            for entry, function in functions.items():
                self.functions[name, entry] = function
            del model
            gc.collect()
            print("Prepared", name, round(time.perf_counter() - start, 3), "client GB", self.check_memory("prepare " + name), flush=True)

    async def run(self, name, inputs, entry="main"):
        result = await self.functions[name, entry]({k: array(v) for k, v in inputs.items()})
        return result

    async def head(self, name, hidden):
        ids = []
        for start in range(0, hidden.shape[-1], 32):
            count = min(32, hidden.shape[-1] - start)
            result = await self.run(name, dict(hidden=tile(hidden, start, 32)))
            scores, local = read(result, "scores")[0, :, 0], read(result, "indices")[0, :, 0]
            winners = scores.argmax(axis=0)
            ids.extend((local[winners, np.arange(32)].astype(np.int32) + winners * 2048)[:count].tolist())
        return collapse(ids)

    async def transcribe(self, pcm, diagnostics=None):
        start = phase = time.perf_counter()
        features = self.extractor(torch.from_numpy(pcm))["input_features"].numpy().transpose(0, 2, 1)[:, :, None, :].astype(np.float16)
        frames = features.shape[-1]
        stats = dict(features=time.perf_counter() - phase)
        phase = time.perf_counter()
        width, halo = self.metadata["encoder_tile"], self.metadata["encoder_halo"]
        middle = width - 2 * halo
        hidden = features
        importance = np.zeros((1, 1, 1, frames), dtype=np.float16)
        multi = np.empty((1, 4096, 1, frames), dtype=np.float16)
        pooled = np.empty((1, 1024, 1, (frames + 3) // 4), dtype=np.float16)
        middle_layer = self.config["encoder_config"]["self_conditioning_layer"] - 1
        for layer in range(16):
            next_hidden = np.empty((1, 1024, 1, frames), dtype=np.float16)
            for left in range(0, frames, middle):
                count = min(middle, frames - left)
                positions = np.arange(left - halo, left - halo + width)
                valid = ((positions >= 0) & (positions < frames)).astype(np.float16).reshape(1, 1, 1, width)
                mask = np.broadcast_to((1 - valid.reshape(width // 200, 200, 1, 1)) * np.float16(-40000),
                                       (width // 200, 200, 1, 200)).copy()
                result = await self.run(f"encoder_{layer}", dict(hidden=tile(hidden, left - halo, width), mask=mask,
                    valid=valid, importance=tile(importance, left - halo, width)))
                next_hidden[..., left:left + count] = read(result, "output")[..., halo:halo + count]
                if layer == middle_layer:
                    importance[..., left:left + count] = read(result, "aux")[..., halo:halo + count]
                if layer == 15:
                    pool_count = (count + 3) // 4
                    pooled[..., left // 4:left // 4 + pool_count] = read(result, "aux")[..., halo // 4:halo // 4 + pool_count]
            hidden = next_hidden
            if layer in [3, 7, 11, 15]:
                offset = (layer // 4) * 1024
                multi[:, offset:offset + 1024] = hidden
            print("Encoder", layer + 1, "elapsed", round(time.perf_counter() - phase, 3),
                  "client GB", self.check_memory(f"encoder {layer + 1}"), flush=True)
        stats["encoder"] = time.perf_counter() - phase
        if diagnostics:
            np.save(diagnostics / "encoder_multi.npy", multi)
            np.save(diagnostics / "encoder_pooled.npy", pooled)
        del hidden, next_hidden, importance, features
        phase = time.perf_counter()
        ctc = await self.head("ctc_head", pooled)
        del pooled
        stats["ctc_head"] = time.perf_counter() - phase
        draft = self.tokenizer.decode(ctc)
        print("Draft", draft, flush=True)
        phase = time.perf_counter()
        projector_width = self.metadata["encoder_frames"]
        audio_count = frames // 5
        audio = np.empty((1, 2048, 1, audio_count), dtype=np.float16)
        for left in range(0, frames, projector_width):
            valid = (np.arange(projector_width) + left < frames).astype(np.float16).reshape(1, 1, 1, projector_width)
            result = await self.run("projector", dict(multi=tile(multi, left, projector_width), valid=valid))
            count = min(projector_width // 5, audio_count - left // 5)
            audio[..., left // 5:left // 5 + count] = read(result, "output")[..., :count]
        del multi
        stats["projector"] = time.perf_counter() - phase
        phase = time.perf_counter()
        slots = edit_slots(ctc)
        text = self.embeddings[slots].T[None, :, None, :] * np.float16(12)
        hidden = np.concatenate([audio, text], axis=-1)
        length = hidden.shape[-1]
        if diagnostics:
            np.save(diagnostics / "editor_input.npy", hidden)
        del audio, text
        hidden, per_layer = await self.edit(hidden, diagnostics)
        stats["editor"] = time.perf_counter() - phase
        phase = time.perf_counter()
        tokens = await self.head("editor_head", hidden[..., audio_count:])
        stats["editor_head"] = time.perf_counter() - phase
        return dict(text=self.tokenizer.decode(tokens), draft=draft, token_ids=tokens, ctc_tokens=ctc,
                    frames=frames, editor_positions=length, audio_positions=audio_count,
                    configured_editor_positions=self.config["text_config"]["max_position_embeddings"],
                    exceeds_configured_editor_context=length > self.config["text_config"]["max_position_embeddings"],
                    seconds=time.perf_counter() - start, stages=stats, editor_layer_seconds=per_layer)

    async def edit(self, hidden, diagnostics=None, layer_limit=40):
        length = hidden.shape[-1]
        qwidth, kwidth = self.metadata["query_tile"], self.metadata["key_tile"]
        angles = np.arange(length, dtype=np.float32)[None, :] * np.power(np.float32(10000),
                  -2 * (np.arange(128, dtype=np.float32) % 64) / 128)[:, None]
        cosines = np.cos(angles).astype(np.float16)[None, :, None, :]
        sines = np.sin(angles).astype(np.float16)[None, :, None, :]
        del angles
        attention = self.functions["attention", "main"]
        per_layer = []
        for layer in range(layer_limit):
            layer_start = time.perf_counter()
            query = np.empty((1, 2048, 1, length), dtype=np.float16)
            key = np.empty((1, 512, 1, length), dtype=np.float16)
            value = np.empty_like(key)
            for left in range(0, length, qwidth):
                count = min(qwidth, length - left)
                result = await self.run(f"editor_{layer}", dict(hidden=tile(hidden, left, qwidth),
                    cos=tile(cosines, left, qwidth), sin=tile(sines, left, qwidth)), entry="project")
                for target, name in [(query, "query"), (key, "key"), (value, "value")]:
                    target[..., left:left + count] = read(result, name)[..., :count]
            keys = []
            for left in range(0, length, kwidth):
                mask = np.zeros((1, kwidth, 1, 1), dtype=np.float16)
                mask[:, min(kwidth, length - left):] = -40000
                keys.append(dict(key=array(tile(key, left, kwidth)), value=array(tile(value, left, kwidth)), mask=array(mask)))
            del key, value
            next_hidden = np.empty_like(hidden)
            for left in range(0, length, qwidth):
                query_array = array(tile(query, left, qwidth))
                merged, maximum, mass = None, None, None
                for inputs in keys:
                    result = await attention(dict(query=query_array, **inputs))
                    mean = read(result, "output").astype(np.float32).reshape(16, 128, qwidth)
                    next_max = read(result, "maximum").astype(np.float32).reshape(16, 1, qwidth)
                    next_mass = read(result, "mass").astype(np.float32).reshape(16, 1, qwidth)
                    if merged is None:
                        merged, maximum, mass = mean, next_max, next_mass
                    else:
                        new_max = np.maximum(maximum, next_max)
                        old_mass = mass * np.exp(maximum - new_max)
                        new_mass = next_mass * np.exp(next_max - new_max)
                        total = old_mass + new_mass
                        merged *= old_mass / total
                        merged += mean * (new_mass / total)
                        maximum, mass = new_max, total
                attended = merged.reshape(1, 2048, 1, qwidth).astype(np.float16)
                result = await self.run(f"editor_{layer}", dict(hidden=tile(hidden, left, qwidth), attended=attended), entry="finish")
                count = min(qwidth, length - left)
                next_hidden[..., left:left + count] = read(result, "output")[..., :count]
            hidden = next_hidden
            if diagnostics:
                np.save(diagnostics / f"editor_layer_{layer + 1}.npy", hidden)
            if not np.isfinite(hidden).all():
                raise ValueError(f"Nonfinite editor layer {layer}")
            per_layer.append(time.perf_counter() - layer_start)
            print("Editor", layer + 1, "positions", length, "seconds", round(per_layer[-1], 3),
                  "client GB", self.check_memory(f"editor {layer + 1}"), flush=True)
            if diagnostics and (layer + 1) % 8 == 0:
                np.save(diagnostics / f"editor_{layer + 1}.npy", hidden)
            del query, keys
        return hidden, per_layer


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--warmup-audio", type=Path)
    p.add_argument("--warmup-reference", type=Path, help="Require the warmup transcript to match this reference JSON")
    p.add_argument("--warmup-diagnostics", type=Path)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--diagnostics", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    pcm, rate = sf.read(args.audio, dtype="float32")
    assert rate == 16000 and pcm.ndim == 1
    if args.diagnostics:
        args.diagnostics.mkdir(parents=True, exist_ok=True)
    runtime = Runtime(args.model, args.checkpoint)
    start = time.perf_counter()
    await runtime.prepare()
    load = time.perf_counter() - start
    if args.warmup_audio:
        warmup, sr = sf.read(args.warmup_audio, dtype="float32")
        assert sr == 16000 and warmup.ndim == 1
        if args.warmup_diagnostics:
            args.warmup_diagnostics.mkdir(parents=True, exist_ok=True)
        warmup_result = await runtime.transcribe(warmup, args.warmup_diagnostics)
        print("Warmup transcript", warmup_result["text"], flush=True)
        if args.warmup_reference:
            expected = json.loads(args.warmup_reference.read_text())["text"]
            if warmup_result["text"] != expected:
                save_json(args.output.with_suffix(".warmup-mismatch.json"), warmup_result)
                raise ValueError("Warmup transcript differs from the required reference; not timing long audio yet")
        print("Warmup validation passed", flush=True)
    records = []
    for index in range(args.runs):
        record = await runtime.transcribe(pcm, args.diagnostics)
        records.append(record)
        report = dict(runtime="Core AI tiled, ANE preference, Python orchestration", metadata=runtime.metadata,
                      audio=str(args.audio), audio_seconds=len(pcm) / rate, load_seconds=load,
                      warmup_audio=str(args.warmup_audio) if args.warmup_audio else None,
                      diagnostic_output_enabled=args.diagnostics is not None,
                      memory_samples=runtime.memory_samples,
                      peak_resident_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      memory_scope="Client process peak RSS, including loading; excludes external driver allocations",
                      runs=records)
        save_json(args.output, report)
        print("Completed", index + 1, record["seconds"], record["text"], flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        asyncio.run(main())
