"""Run serial, resumable Glade CLI qualification against explicit local fixtures.

Reports and models belong outside the checkout. This runner neither publishes
model cards nor submits results; review/import the original reports separately.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def model_identity(directory):
    return {name: digest(directory / name) if (directory / name).exists() else None
            for name in ("metadata.json", ".snapshot.json")}


def same_model_identity(expected, directory, snapshot_archive):
    current = model_identity(directory)
    if expected == current:
        return True
    if not expected or expected.get("metadata.json") != current["metadata.json"]:
        return False
    snapshot = directory / ".snapshot.json"
    return (snapshot_archive.exists() and snapshot.exists()
            and digest(snapshot_archive) == expected.get(".snapshot.json")
            and json.loads(snapshot_archive.read_text()) == json.loads(snapshot.read_text()))


def run(command, log, timeout):
    with log.open("w") as output:
        subprocess.run(command, stdout=output, stderr=subprocess.STDOUT,
                       check=True, timeout=timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--texts-json", type=Path)
    parser.add_argument("--tts-voice")
    parser.add_argument("--tts-seed", type=int, default=42)
    parser.add_argument("--tts-device", choices=("automatic", "cpu", "gpu"), default="automatic")
    parser.add_argument("--tts-batches", default="1")
    parser.add_argument("--tts-policies", default="overlapped")
    parser.add_argument("--tts-modes", default="complete")
    parser.add_argument("--asr-decoding", choices=("tdt", "ctc"), default="tdt")
    parser.add_argument("--runs", type=int, default=3, choices=range(1, 21))
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("Timeout must be positive")
    cli = args.cli.resolve(strict=True)
    audio = args.audio.resolve(strict=True)
    text = args.text.resolve(strict=True)
    texts_json = args.texts_json.resolve(strict=True) if args.texts_json else None
    if args.tts_seed < 0 or args.tts_seed > 2**64 - 1:
        parser.error("Seed must fit an unsigned 64-bit integer")
    if texts_json:
        texts = json.loads(texts_json.read_text())
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) and t.strip() for t in texts):
            parser.error("Texts JSON must be a nonempty list of nonempty strings")
    store = args.store.resolve()
    output = args.output.resolve()
    if store == output or store in output.parents or output in store.parents:
        parser.error("Use separate model-store and report directories")
    output.mkdir(parents=True, exist_ok=True)
    catalog_text = subprocess.check_output(
        [str(cli), "models", "list", "--store", str(store)], text=True)
    catalog = {}
    for line in catalog_text.splitlines():
        fields = line.split("\t", 3)
        if len(fields) == 4:
            catalog[fields[0]] = {"task": fields[1], "name": fields[3]}
    invalid = [key for key in args.ids
               if key not in catalog or catalog[key]["task"] not in ("asr", "liveASR", "tts")]
    if invalid:
        parser.error("Choose ASR/TTS catalog IDs: " + ", ".join(invalid))
    identity = {"runner_sha256": digest(Path(__file__)),
                "cli_sha256": digest(cli), "audio_sha256": digest(audio),
                "text_sha256": digest(text), "runs": args.runs,
                "texts_json_sha256": digest(texts_json) if texts_json else None,
                "asr_decoding": args.asr_decoding,
                "tts": {"voice": args.tts_voice, "seed": args.tts_seed,
                        "device": args.tts_device, "batches": args.tts_batches,
                        "policies": args.tts_policies, "modes": args.tts_modes}}
    events_path = output / "queue.jsonl"
    failures = 0
    for key in dict.fromkeys(args.ids):
        model = catalog[key]
        task = "tts" if model["task"] == "tts" else "asr"
        report = output / (key + ".json")
        receipt = output / (key + ".receipt.json")
        inventory_path = output / (key + ".inventory.json")
        directory = store / key
        snapshot_archive = output / "snapshots" / key / ".snapshot.json"
        if receipt.exists():
            previous = json.loads(receipt.read_text())
            if (previous.get("status") == "complete" and previous.get("identity") == identity
                    and same_model_identity(previous.get("model_identity"), directory, snapshot_archive)
                    and inventory_path.exists()
                    and previous.get("inventory_sha256") == digest(inventory_path)
                    and report.exists() and previous.get("report_sha256") == digest(report)):
                print(key, "already complete", flush=True)
                continue
        if report.exists():
            raise RuntimeError(f"Unreviewed existing report: {report}")
        record = {"model": key, "task": task, "started_at": now(), "identity": identity}
        try:
            print(key, "downloading", flush=True)
            run([str(cli), "models", "download", key, "--store", str(store)],
                output / (key + ".download.log"), args.timeout)
            record["model_identity"] = model_identity(directory)
            snapshot = directory / ".snapshot.json"
            if snapshot.exists():
                snapshot_archive.parent.mkdir(parents=True, exist_ok=True)
                snapshot_archive.write_bytes(snapshot.read_bytes())
            inventory = []
            for path in sorted(directory.rglob("*")):
                relative = path.relative_to(directory)
                if path.is_file() and not any(part.startswith(".") for part in relative.parts):
                    inventory.append({"file": str(relative), "sha256": digest(path),
                                      "sizeBytes": path.stat().st_size})
            inventory_path.write_text(json.dumps(inventory, indent=2) + "\n")
            record["inventory_sha256"] = digest(inventory_path)
            command = [str(cli), "benchmark", task]
            if task == "asr":
                command.append(str(audio))
                command += ["--decoding", args.asr_decoding]
            command += ["--model", key, "--store", str(store), "--runs", str(args.runs),
                        "--output", str(report)]
            if task == "tts":
                command += ["--texts-json", str(texts_json)] if texts_json else ["--text-file", str(text)]
                command += ["--batches", args.tts_batches, "--modes", args.tts_modes,
                            "--policies", args.tts_policies, "--seed", str(args.tts_seed),
                            "--device", args.tts_device]
                voice = args.tts_voice or ("af_heart" if key in ("kokoro", "paradee", "paradee-v1") else None)
                if voice:
                    command += ["--voice", voice]
            record["command"] = command
            record["power_settings"] = subprocess.check_output(["pmset", "-g"], text=True)
            print(key, "benchmarking", flush=True)
            started = time.monotonic()
            run(command, output / (key + ".log"), args.timeout)
            record["process_seconds"] = time.monotonic() - started
            record["power_settings_after"] = subprocess.check_output(["pmset", "-g"], text=True)
            measurements = json.loads(report.read_text())
            if not isinstance(measurements, list) or not measurements:
                raise ValueError("Empty benchmark report")
            for measurement in measurements:
                samples = measurement.get("samples", [])
                if len(samples) != args.runs:
                    raise ValueError("Incomplete benchmark sample count")
                for sample in samples:
                    if not all(isinstance(sample.get(k), (int, float))
                               and math.isfinite(sample[k]) and sample[k] > 0
                               for k in ("seconds", "audioSeconds")):
                        raise ValueError("Invalid timing/audio duration")
            record.update(status="complete", report_sha256=digest(report))
            print(key, "complete", flush=True)
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            failures += 1
            record.update(status="failed", error=str(error))
            print(key, "failed:", error, flush=True)
        record["finished_at"] = now()
        receipt.write_text(json.dumps(record, indent=2) + "\n")
        with events_path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
