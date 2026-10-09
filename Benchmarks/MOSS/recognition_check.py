"""Check generated speech through the native ASR CLI with a disk-space reserve."""
import argparse
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--languages", default="zh,ja")
    parser.add_argument("--label", default="qwen")
    parser.add_argument("--qwen-decoder", choices=["ane", "gpu"])
    parser.add_argument("--reserve-gib", type=float, default=20)
    args = parser.parse_args()
    reserve = int(args.reserve_gib * 1024**3)
    report = {"kind": "functional ASR check of generated audio", "model": str(args.model),
              "storage_reserve_bytes": reserve, "cases": []}
    for code in args.languages.split(","):
        transcript = args.output / f"{code}-{args.label}-recognized.txt"
        command = [str(args.cli), "asr", str(args.output / f"{code}.wav"),
                   "--model", str(args.model), "--language", code, "--output", str(transcript)]
        if args.qwen_decoder:
            command += ["--qwen-decoder", args.qwen_decoder]
        case = {"code": code, "command": command, "storage": []}
        if shutil.disk_usage("/").free < reserve:
            raise SystemExit("Free storage is already below the qualification reserve")
        with (args.output / f"{code}-{args.label}-recognition.log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
            begin = time.monotonic()
            try:
                while process.poll() is None:
                    free = shutil.disk_usage("/").free
                    case["storage"].append({"seconds": time.monotonic()-begin, "free_bytes": free})
                    if free < reserve:
                        case["stopped_for_storage"] = True
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                        break
                    if time.monotonic()-begin > 900:
                        raise TimeoutError("ASR preparation/recognition exceeded fifteen minutes")
                    time.sleep(2)
                case["exit_code"] = process.wait()
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        if case["exit_code"] == 0:
            case["text"] = transcript.read_text()
        report["cases"].append(case)
        (args.output / f"{args.label}-check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
        print(code, args.label, "exit", case["exit_code"], flush=True)
        if case["exit_code"] != 0:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
