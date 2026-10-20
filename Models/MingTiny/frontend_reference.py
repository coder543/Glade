"""Capture the released Tiny task/prompt contract without loading model weights."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

REPOSITORY = "inclusionAI/Ming-3.0-tts-tiny"
REVISION = "b170071302cb0b06435ea784787b119f40a08be8"
SOURCE_REVISION = "e999c39fa676722aaa9ea29b5aa19a90525b271f"


def requests():
    reference = dict(prompt_wav="reference-a.wav", prompt_text="A short reference sentence.")
    texts = {
        "en": "The garden will remain open until sunset.",
        "zh": "雨后的山谷很安静，远处亮起了一盏温暖的灯。",
        "ja": "あなた、ご自分のことばかりですのね。",
        "ko": "오늘 저녁에는 비가 올 것 같아요.",
        "de": "Der Garten bleibt bis Sonnenuntergang geöffnet.",
        "fr": "Le vieux phare veille encore sur la baie.",
        "es": "El jardín permanece abierto hasta el atardecer.",
    }
    rows = []
    for language, text in texts.items():
        rows.append(dict(id="language-" + language, request=dict(
            task="seed" if language in ("en", "zh") else "multilingual",
            text=text, target_language=language, **reference), prompt_latent_tokens=7))
    rows.append(dict(id="basic", request=dict(task="basic", text=texts["en"],
                                            prompt_wav="reference-a.wav", speed="慢速",
                                            pitch="高", volume="中")))
    for emotion in ("happy", "sad", "angry", "neutral", "surprised", "fearful", "disgusted"):
        rows.append(dict(id="emotion-" + emotion, request=dict(
            task="emotion", text=texts["en"], prompt_wav="reference-a.wav", emotion=emotion)))
    for dialect in ("cantonese", "sichuanese"):
        rows.append(dict(id="dialect-" + dialect, request=dict(
            task="dialect", text=texts["zh"], prompt_wav="reference-a.wav", dialect=dialect)))
    rows.append(dict(id="voice-design", request=dict(
        task="voice_design", text=texts["en"], style="  A calm, clear adult narrator.  ")))
    for voice in ("US_James", "US_Stella", "US_Emma", "UK_George", "UK_Charlotte", "灵小柔", "灵楷"):
        rows.append(dict(id="ip-" + voice, request=dict(task="ip", text=texts["en"], ip=voice)))
    rows.extend([
        dict(id="freeform-masked", request=dict(task="freeform", text=texts["en"],
                                              instruction="Speak softly and clearly.")),
        dict(id="freeform-reference", request=dict(task="freeform", text=texts["en"],
                                                 prompt_wav="reference-a.wav",
                                                 instruction="Speaking instruction: Sound curious.")),
        dict(id="paralinguistic", request=dict(task="paralinguistic",
             text="[Breathing] Well, [Uhm] that is surprising! [Laughter]",
             target_language="en", **reference), prompt_latent_tokens=3),
        dict(id="podcast-two", request=dict(task="podcast",
             text="  speaker_1: Hello.\n\nspeaker_2: Hi!\n speaker_1: Welcome back.",
             prompt_wav=["reference-a.wav", "reference-b.wav"],
             prompt_text=["This is the first reference.", "This is the second reference."]),
             prompt_latent_tokens=11),
        dict(id="podcast-three", request=dict(task="podcast",
             text="speaker_3: 谢谢。\nspeaker_1: Hello!\nspeaker_2: Bonjour.",
             prompt_wav=["reference-a.wav", "reference-b.wav", "reference-c.wav"],
             prompt_text=["第一位。", "Second voice.", "Troisième voix."]),
             prompt_latent_tokens=13),
    ])
    edge_texts = [
        "  Leading and trailing spaces. \t",
        "One\nTwo\n\nThree\r\nFour",
        "I'm sure we'd've understood John's words.",
        "Cafe\u0301, café, naïve, Straße, ﬁancée.",
        "1 12 123 1234 12345 3.14 1,234.50 2026-10-20",
        "NASA, U.S.A., GPU/CPU and AI.",
        "你好、こんにちは、안녕하세요. 🌳🎙️",
        "[Cough] (laughing) [Question-ei] [Surprise-oh]",
        "A\u00a0nonbreaking space,\u2009thin space, and\tTAB.",
        "<audioPatch> literal added-token text <role>ASSISTANT</role>",
    ]
    for index, text in enumerate(edge_texts):
        rows.append(dict(id=f"text-edge-{index}", request=dict(
            task="freeform", text=text, instruction="Read the text naturally.")))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True).strip()
    if revision != SOURCE_REVISION:
        raise ValueError(f"Expected upstream source {SOURCE_REVISION}, found {revision}")
    sys.path.insert(0, str(args.source))
    from ming_tiny import prompt_contract, task_protocol
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer

    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.checkpoint, local_files_only=True)
    assert prompt_contract.ensure_base_tokenizer(tokenizer) == 0
    config = json.loads((args.checkpoint / "config.json").read_text())["tts_config"]
    assert prompt_contract.prompt_format(config) == "base_v1"
    captured_texts = set()

    class RecordingTokenizer:
        def __getattr__(self, name):
            return getattr(tokenizer, name)

        def encode(self, text, add_special_tokens=False):
            captured_texts.add(text)
            return tokenizer.encode(text, add_special_tokens=add_special_tokens)

    recording = RecordingTokenizer()
    rows = requests()
    for row in rows:
        request = task_protocol.resolve_task_request(**row["request"])
        row["resolved"] = asdict(request)
        row["seed"] = task_protocol.resolve_generation_seed(request.task)
        count = row.setdefault("prompt_latent_tokens", 0)
        if request.conditioning == "multi_speaker":
            ids, positions = prompt_contract.build_multispeaker_tts_prompt_ids(
                recording, request.text, config, speaker_count=len(request.prompt_wav),
                prompt_text=request.prompt_text, prompt_latent_tokens=count,
                target_language=request.target_language,
                include_target_language=request.include_target_language)
            row["generation_frame_bounds"] = list(task_protocol.podcast_generation_frame_bounds(request.text))
        else:
            ids, position = prompt_contract.build_tts_prompt_ids(
                recording, request.text, config, instruction=request.instruction,
                prompt_text=request.prompt_text, prompt_latent_tokens=count, speaker_slot=True,
                assistant_instruction=request.assistant_instruction,
                target_language=request.target_language,
                include_target_language=request.include_target_language)
            positions = [] if position is None else [position]
        row["ids"], row["speaker_positions"] = ids, positions
    assert {row["resolved"]["task"] for row in rows} == set(task_protocol.TASKS)

    spec = json.loads((args.checkpoint / "tokenizer.json").read_text())
    vocabulary = spec["model"]["vocab"]
    used = {token for row in rows for token in row["ids"]}
    needed = {token for token, index in vocabulary.items() if index in used or len(token) == 1}
    merges = spec["model"]["merges"]
    pairs = [entry.split(" ") if isinstance(entry, str) else entry for entry in merges]
    while True:
        before = len(needed)
        for left, right in pairs:
            if left + right in needed:
                needed.update((left, right))
        if len(needed) == before:
            break
    spec["model"]["vocab"] = {token: index for token, index in vocabulary.items() if token in needed}
    spec["model"]["merges"] = [entry for entry, (left, right) in zip(merges, pairs) if left + right in needed]
    validation = json.loads(json.dumps(spec))
    validation["model"]["vocab"] = {token: index for index, token in enumerate(spec["model"]["vocab"])}
    for index, token in enumerate(validation["added_tokens"]):
        token["id"] = len(validation["model"]["vocab"]) + index
    backend = Tokenizer.from_str(json.dumps(validation))
    original_ids = {**vocabulary, **{t["content"]: t["id"] for t in spec["added_tokens"]}}
    for text in captured_texts:
        compact_ids = [original_ids[token] for token in backend.encode(text, add_special_tokens=False).tokens]
        assert compact_ids == tokenizer.encode(text, add_special_tokens=False), text
    source_files = ["ming_tiny/task_protocol.py", "ming_tiny/prompt_contract.py"]
    result = dict(repository=REPOSITORY, revision=REVISION, source_revision=SOURCE_REVISION,
                  source_sha256={name: hashlib.sha256((args.source / name).read_bytes()).hexdigest()
                                 for name in source_files},
                  tts_config=config, eos_token_id=tokenizer.eos_token_id,
                  tokenizer_sha256=hashlib.sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest(),
                  cases=rows,
                  tokenization=[dict(text=text, ids=tokenizer.encode(text, add_special_tokens=False))
                                for text in sorted(captured_texts)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    args.output.with_name("tokenizer-fixture.json").write_text(json.dumps(spec, ensure_ascii=False) + "\n")
    print(json.dumps(dict(cases=len(rows), tokenization_cases=len(captured_texts),
                          vocabulary=len(needed), merges=len(spec["model"]["merges"]))))


if __name__ == "__main__":
    main()
