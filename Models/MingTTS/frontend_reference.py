"""Capture upstream multilingual text, prompt and Chinese TalkerRE fixtures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

from reference import SOURCE_REVISION, validate_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--with-fst", action="store_true")
    args = parser.parse_args()
    validate_source(args.source)
    sys.path.insert(0, str(args.source))
    import prompt_contract
    import tts_tasks
    from frontend.number_en import normalize_numbers
    from frontend.talker_tn.talker_pre_processor import TalkerPreProcessor
    from frontend.talker_tn.talker_re import TalkerRE
    from frontend.text_segment_cut import cut_text_by_semantic_length
    from frontend.toolkit import add_period, preprosess_text
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    prompt_contract.validate_tokenizer(tokenizer, "dense")
    chinese = TalkerRE()
    chinese.update(args.source / "frontend" / "talker_tn" / "talker_re.json")
    texts = {
        "en": "Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade.",
        "zh": "阳光穿过树叶，微风吹过林间空地。欢迎使用 Glade。",
        "ja": "木々の間から日差しが差し込みます。心地よい風が吹いています。",
        "ko": "나무 사이로 햇빛이 비칩니다. 부드러운 바람이 불어옵니다.",
        "de": "Sonnenlicht fällt durch die Bäume. Eine sanfte Brise weht über die Lichtung.",
        "fr": "La lumière du soleil traverse les arbres. Une douce brise souffle dans la clairière.",
        "es": "La luz del sol atraviesa los árboles. Una suave brisa recorre el claro.",
    }
    prompt_rows = []
    prompt_texts = list(texts.items()) + [
        ("en", "Count 12345 items, then visit the cafe\u0301."),
        ("fr", "Le cafe\u0301 propose 12345 boissons."),
    ]
    for language, text in prompt_texts:
        for speakers, prompt_text, latent_steps in [(0, None, 0), (1, "A short reference.", 3)]:
            prompt = tts_tasks.build_tts_prompt(language)
            ids, speaker_positions, latent_position = prompt_contract.build_input_ids(
                tokenizer, "dense", prompt, text, num_speakers=speakers,
                prompt_text=prompt_text, prompt_latent_steps=latent_steps)
            prompt_rows.append(dict(language=language, text=text, prompt=prompt,
                                    num_speakers=speakers, prompt_text=prompt_text,
                                    prompt_latent_steps=latent_steps, ids=ids,
                                    speaker_positions=speaker_positions, latent_position=latent_position))
    controls = [
        ("IP", {"ip": "US_Emma"}), ("BASIC", {"speed": "慢速", "pitch": "中", "volume": "高"}),
        ("EMOTION", {"emotion": "高兴"}), ("DIALECT", {"dialect": "cantonese"}),
        ("VOICE_DESIGN", {"style": "A clear, warm narrator."}),
    ]
    instruction_rows = []
    for task, values in controls:
        instruction = tts_tasks.build_task_instruction(task, **values)
        ids, speaker_positions, latent_position = prompt_contract.build_input_ids(
            tokenizer, "dense", tts_tasks.DEFAULT_TTS_PROMPT, texts["en"], instruction=instruction)
        instruction_rows.append(dict(task=task, controls=values, instruction=instruction, ids=ids))
    english = [
        "NASA sent 3 astronauts in 1969.", "The price is $12.50, or £20.", "We met at 3:45 pm.",
        "This is the 21st version, not the 22nd.", "There were 1,234.56 units.",
        "[Laughter] It costs 12 dollars. [Breathing]", "Call 123-456-7890.",
    ]
    chinese_cases = [
        "今天是2026-10-20。", "日期2026/01/02到2026/12/31。",
        "会议2026年10月20日开始。", "从2026年10月到2027年1月。",
        "在01月02号见面。", "这是2026年。", "价格12.50元。", "价格￥12到$20。",
        "温度-3.5℃，长度2-5米。", "增长5-10%，下降-2%。", "比例1/3和2-3/4。",
        "时间2:00，下午02:05:09。", "明天12:30pm开始。", "时间9:00-10:30。",
        "版本v1.2.3更新了。", "系统版本1.2.3。", "地址192.168.0.1。",
        "电话010-12345678，400-123-4567。", "算式1+2=3，结果5*6。",
        "第一项：1. 开始。", "序列号：AB12-CD34-EF56。", "型号A1B2C3D4。",
        "号码13800138000。", "面积250平方米，重量2公斤。",
        "范围2026-01-02~2027-03-04。", "百分之二十。", "０１２３４５６７８９和①②③。",
        "设置SN:ABC123后重试。", "百分比0.5%。", "数值100000001元。",
        "手机1.2", "FM98.6", "1.2APP", "1.22年", "价格２\u0301元，编号１\ufe0f。",
        "① ١", "① ١元", "版本١.٢.٣", "编号١٢٣", "数字١٢٣。",
    ]
    randomizer = random.Random(42)
    affixes = [
        ("价格", "元"), ("长度", "米"), ("温度", "℃"), ("增长", "%"),
        ("编号", "号"), ("美元", ""), ("第", "次"), ("手机", ""), ("", "公斤"),
    ]
    for _ in range(120):
        before, after = randomizer.choice(affixes)
        first = str(randomizer.randrange(0, 999999))
        second = str(randomizer.randrange(1, 999))
        middle = randomizer.choice(["", "." + second, "-" + second, "/" + second])
        chinese_cases.append(before + first + middle + after + "。")
    chinese_rows = []
    for text in chinese_cases:
        try:
            expected = chinese(text)
        except Exception:
            expected = text  # TalkerTN's explicit fallback on TalkerRE failures.
        chinese_rows.append(dict(text=text, expected=expected))
    preprocessor = TalkerPreProcessor()
    preprocessing = []
    long_texts = [
        "\n".join(f"- Item {index}: We should preserve every word and its punctuation when a long paragraph is divided into synthesis fragments."
                  for index in range(1, 6)),
        " ".join(["A gentle breeze moves quietly through the trees and across the clearing"] * 7),
    ]
    for text in list(texts.values()) + english + chinese_cases[:30] + long_texts:
        prepared = preprosess_text(text)
        preprocessing.append(dict(text=text, preprocessed=prepared, with_period=add_period(prepared),
                                  talker_preprocessed=preprocessor(text),
                                  fragments=cut_text_by_semantic_length(add_period(prepared), 50)["fragments"]))
    result = dict(source_revision=SOURCE_REVISION, prompts=prompt_rows, instructions=instruction_rows,
                  english_numbers=[dict(text=text, expected=normalize_numbers(text)) for text in english],
                  chinese_rules=chinese_rows, preprocessing=preprocessing)
    if args.with_fst:
        from frontend.talker_tn.talker_tn import TalkerTN
        from ming_tts import MingTTS

        normalizer = TalkerTN()
        result["normalization"] = [
            dict(text=text, expected=normalizer.normalize(text))
            for text in english + chinese_cases[:30]
        ]
        # Only pure frontend methods are used; bypass the model-loading init.
        pipeline = MingTTS.__new__(MingTTS)
        pipeline.text_normalization = True
        pipeline._normalizer = normalizer
        cases = [(language, text, "TTS", None) for language, text in texts.items()]
        cases += [("en", text, "TTS", None) for text in english + long_texts]
        cases += [("zh", text, "TTS", None) for text in chinese_cases[:30]]
        cases += [
            ("en", "A cafe\u0301 has 12345 customers.", "TTS", None),
            ("en", "[Laughter] I paid $12.50 for 3 items. [Breathing]", "TTS", None),
            ("zh", "[Laughter] 今天是2026年10月20日。[Breathing]", "TTS", None),
            ("en", long_texts[0], "STYLE", {"style": "A clear, warm narrator."}),
            ("zh", texts["zh"] * 8, "STYLE", {"style": "温柔而清晰的声音。"}),
        ]
        prepared = []
        for language, text, task, controls in cases:
            request = tts_tasks.build_task_generation_kwargs(
                task, text=text, language_id=language, controls=controls)
            fragments = pipeline.prepare_text(
                request["text"], request["taskname"], request["text_language"], 50)
            ids = [
                prompt_contract.build_input_ids(
                    tokenizer, "dense", request["prompt"], fragment,
                    instruction=request["instruction"])[0]
                for fragment in fragments
            ]
            prepared.append(dict(text=text, language=language, task=task, controls=controls,
                                 fragments=fragments, prompt=request["prompt"],
                                 instruction=request["instruction"], prompt_ids=ids))
        result["prepared_text"] = prepared
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    # Preserve just the BPE merge closure of the prompt fixtures for routine,
    # model-free Swift tests. Original token IDs and relative merge ranks stay.
    tokenizer_spec = json.loads((args.checkpoint / "tokenizer.json").read_text())
    used_ids = {token for row in prompt_rows + instruction_rows for token in row["ids"]}
    for row in result.get("prepared_text", []):
        used_ids.update(token for ids in row["prompt_ids"] for token in ids)
    vocabulary = tokenizer_spec["model"]["vocab"]
    needed = {token for token, index in vocabulary.items() if index in used_ids or len(token) == 1}
    merges = tokenizer_spec["model"]["merges"]
    pairs = [entry.split(" ") if isinstance(entry, str) else entry for entry in merges]
    changed = True
    while changed:
        before = len(needed)
        for left, right in pairs:
            if left + right in needed:
                needed.update((left, right))
        changed = len(needed) != before
    tokenizer_spec["model"]["vocab"] = {token: index for token, index in vocabulary.items() if token in needed}
    tokenizer_spec["model"]["merges"] = [
        entry for entry, (left, right) in zip(merges, pairs) if left + right in needed
    ]
    compact_path = args.output.with_name("tokenizer-fixture.json")
    compact_path.write_text(json.dumps(tokenizer_spec, ensure_ascii=False) + "\n")
    from tokenizers import Tokenizer

    # Hugging Face's Rust tokenizer rewrites added-token IDs for a sparse
    # vocabulary. Validate merge behavior with temporary dense IDs, translating
    # output token spellings back to the original IDs used by the Swift fixture.
    validation_spec = json.loads(json.dumps(tokenizer_spec))
    validation_spec["model"]["vocab"] = {
        token: index for index, token in enumerate(tokenizer_spec["model"]["vocab"])
    }
    for index, token in enumerate(validation_spec["added_tokens"]):
        token["id"] = len(validation_spec["model"]["vocab"]) + index
    backend = Tokenizer.from_str(json.dumps(validation_spec))
    original_ids = {**vocabulary, **{token["content"]: token["id"] for token in tokenizer_spec["added_tokens"]}}

    class CompactTokenizer:
        unk_token_id = None

        def convert_tokens_to_ids(self, token):
            return original_ids.get(token)

        def encode(self, text, add_special_tokens=False):
            return [original_ids[token] for token in backend.encode(text, add_special_tokens=add_special_tokens).tokens]

    compact = CompactTokenizer()
    prompt_contract.validate_tokenizer(compact, "dense")
    for row in prompt_rows:
        ids, _, _ = prompt_contract.build_input_ids(
            compact, "dense", row["prompt"], row["text"], num_speakers=row["num_speakers"],
            prompt_text=row["prompt_text"], prompt_latent_steps=row["prompt_latent_steps"])
        if ids != row["ids"]:
            raise AssertionError("Compact tokenizer changed prompt fixture tokens")
    for row in instruction_rows:
        ids, _, _ = prompt_contract.build_input_ids(
            compact, "dense", tts_tasks.DEFAULT_TTS_PROMPT, texts["en"], instruction=row["instruction"])
        if ids != row["ids"]:
            raise AssertionError("Compact tokenizer changed instruction fixture tokens")
    for row in result.get("prepared_text", []):
        for fragment, expected in zip(row["fragments"], row["prompt_ids"]):
            ids, _, _ = prompt_contract.build_input_ids(
                compact, "dense", row["prompt"], fragment, instruction=row["instruction"])
            if ids != expected:
                raise AssertionError("Compact tokenizer changed normalized prompt fixture tokens")
    print(json.dumps({key: len(value) for key, value in result.items() if isinstance(value, list)}))


if __name__ == "__main__":
    main()
