"""Explicit native Swift synthesis checks; never run by routine unit tests."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path


CASES = [
    ("fr", "French", [
        "La lumière du soleil traverse les arbres. Une brise légère fait bouger les feuilles. Nous suivons le chemin jusqu'à une petite clairière, puis nous nous arrêtons pour écouter les oiseaux.",
        "La réunion commence à 8 h 30. En 2026, la NASA prépare une nouvelle mission. Nous avons réservé 17 places et le billet coûte 12 euros."
    ]),
    ("es", "Spanish", [
        "La luz del sol atraviesa los árboles. Una brisa suave mueve las hojas. Seguimos el sendero hasta un pequeño claro y nos detenemos para escuchar a los pájaros.",
        "La reunión empieza a las 8:30. En 2026, la NASA prepara una nueva misión. Hemos reservado 17 plazas y el billete cuesta 12 euros."
    ]),
    ("de", "German", [
        "Das Sonnenlicht fällt durch die Bäume. Eine leichte Brise bewegt die Blätter. Wir folgen dem Weg bis zu einer kleinen Lichtung und bleiben stehen, um den Vögeln zuzuhören.",
        "Die Besprechung beginnt um 8:30 Uhr. Im Jahr 2026 plant die NASA eine neue Mission. Wir haben 17 Plätze reserviert und die Fahrkarte kostet 12 Euro."
    ]),
    ("ar", "Arabic", [
        "تتسلل أشعة الشمس بين الأشجار، ويحرك النسيم اللطيف أوراقها. نسير على الطريق حتى نصل إلى مساحة صغيرة مفتوحة، ثم نتوقف لنستمع إلى أصوات الطيور.",
        "يبدأ الاجتماع في الساعة 8:30 صباحاً. في عام 2026 نخطط لمشروع جديد. حجزنا 17 مقعداً، وسعر التذكرة 12 دولاراً."
    ]),
    ("zh", "Chinese", [
        "阳光穿过树林，微风轻轻吹动树叶。我们沿着小路来到一片空地，停下来听鸟儿唱歌。这里很安静，适合坐下来休息一会儿。",
        "会议上午8点30分开始。2026年，美国航空航天局正在准备一次新的任务。我们预订了17个座位，每张票的价格是12元。"
    ]),
    ("ja", "Japanese", [
        "木々の間から日差しが差し込み、穏やかな風が葉を揺らしています。小道を歩いて広場に着いたら、立ち止まって鳥の声を聞きましょう。ここは静かで、少し休むのにちょうどよい場所です。",
        "会議は午前8時30分に始まります。2026年、NASAは新しいミッションを準備しています。席を17人分予約しました。切符は一枚1200円です。"
    ]),
    ("th", "Thai", [
        "แสงแดดส่องผ่านต้นไม้ ลมเบา ๆ พัดใบไม้ เราเดินตามทางไปถึงลานเล็ก ๆ แล้วหยุดฟังเสียงนก ที่นี่เงียบสงบและเหมาะสำหรับการพักผ่อน",
        "การประชุมเริ่มเวลา 8 โมง 30 นาที ในปี 2026 เราจองที่นั่งไว้ 17 ที่ และตั๋วราคา 120 บาท"
    ]),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recognizer", type=Path)
    parser.add_argument("--recognize-only", action="store_true")
    parser.add_argument("--languages", default="fr,es,de,ar",
                        help="Comma-separated sample codes; default representative set: fr,es,de,ar")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "results.json"
    if report_path.exists() and not args.recognize_only:
        parser.error("Choose a new output directory to preserve previous qualification results")
    report = json.loads(report_path.read_text()) if args.recognize_only else {
        "schema_version": 1,
        "kind": "multilingual functional smoke check, not a performance or perceptual study",
        "cli_sha256": hashlib.sha256(args.cli.read_bytes()).hexdigest(),
        "voice": "example-kokoro-heart", "seed": 42,
        "memory_policy": "phased", "batch_size": 1, "cases": []
    }
    if not args.recognize_only:
        selected = set(args.languages.split(","))
        if not selected.issubset({code for code, _, _ in CASES}):
            parser.error("Unknown sample language code")
        for code, language, texts in CASES:
            if code not in selected:
                continue
            source = args.output / f"{code}-input.json"
            source.write_text(json.dumps(texts, ensure_ascii=False, indent=2) + "\n")
            audio = args.output / f"{code}.wav"
            command = [str(args.cli), "tts", "--model", str(args.model),
                       "--texts-json", str(source), "--language", language,
                       "--voice", report["voice"], "--seed", "42",
                       "--memory", "phased", "--batch-size", "1",
                       "--output", str(audio)]
            begin = time.monotonic()
            with (args.output / f"{code}-synthesis.log").open("w") as log:
                completed = subprocess.run(command, stdout=log, stderr=log, timeout=600)
            case = {"language": language, "code": code, "source_texts": texts,
                    "exit_code": completed.returncode,
                    "process_seconds_including_preparation": time.monotonic() - begin,
                    "audio_file": audio.name, "command": command}
            if completed.returncode == 0:
                case["audio_sha256"] = hashlib.sha256(audio.read_bytes()).hexdigest()
            report["cases"].append(case)
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            print(f"{language}: synthesis exit {completed.returncode}", flush=True)
            if completed.returncode != 0:
                raise SystemExit(f"Synthesis failed: {args.output / (code + '-synthesis.log')}")
    # Recognition happens after every synthesis process has released its weights.
    if args.recognizer:
        for case in report["cases"]:
            code = case["code"]
            transcript = args.output / f"{code}-recognized.txt"
            command = [str(args.cli), "asr", str(args.output / case["audio_file"]),
                       "--model", str(args.recognizer), "--language", code,
                       "--output", str(transcript)]
            with (args.output / f"{code}-recognition.log").open("w") as log:
                completed = subprocess.run(command, stdout=log, stderr=log, timeout=600)
            case["recognition_exit_code"] = completed.returncode
            if completed.returncode == 0:
                case["recognized_text"] = transcript.read_text()
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            print(f"{case['language']}: recognition exit {completed.returncode}", flush=True)
            if completed.returncode != 0:
                raise SystemExit(f"Recognition failed: {args.output / (code + '-recognition.log')}")


if __name__ == "__main__":
    main()
