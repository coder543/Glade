#!/usr/bin/env python3
"""Package original permissive CJK data and Charsiu pronunciation parameters.

Run after export-misaki.py in the same isolated authoring environment. This
does not import, execute or package eSpeak/phonemizer code.
"""
import argparse
import hashlib
import importlib.resources
import json
from pathlib import Path
import shutil
import sqlite3
import zlib


def license_file(output, language, name):
    source = Path(__file__).resolve().parent / "licenses" / (language + "-" + name + ".txt")
    shutil.copyfile(source, output / name)


def write_json(path, value, compressed=False):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    path.write_bytes(zlib.compress(raw, 9)[2:-4] if compressed else raw)


def japanese(output, dictionary):
    from misaki.cutlet import HEPBURN, JA_WORDS, Katakana_Phonetic_Extensions
    target = output / "japanese"
    target.mkdir(exist_ok=True)
    write_json(target / "mapping.json", dict(hepburn=HEPBURN, extensions=Katakana_Phonetic_Extensions, words=sorted(JA_WORDS)))
    digest, files = hashlib.sha256(), {}
    for name in ["sys.dic", "matrix.bin", "char.bin", "unk.dic", "dicrc", "mecabrc"]:
        source = dictionary / name
        digest.update(name.encode())
        packed = name in ["sys.dic", "matrix.bin"]
        stored = name + ".zlib" if packed else name
        compressor = zlib.compressobj(9, wbits=-15)
        with source.open("rb") as src, (target / stored).open("wb") as dst:
            while block := src.read(1024 * 1024):
                digest.update(block)
                dst.write(compressor.compress(block) if packed else block)
            if packed:
                dst.write(compressor.flush())
        files[name] = dict(stored=stored, codec="deflate" if packed else "raw", bytes=source.stat().st_size)
    write_json(target / "dictionary.json", dict(format="misaki-unidic-v1", identifier=digest.hexdigest(), files=files))
    shutil.copyfile(dictionary / "BSD", target / "BSD")
    shutil.copyfile(Path(__file__).resolve().parents[2] / "Sources/MisakiMeCab/vendor/LICENSE", target / "MECAB-LICENSE")
    license_file(target, "japanese", "CUTLET-LICENSE")


def mandarin(output):
    import jieba
    from jieba.finalseg import start_P, trans_P, emit_P
    from pypinyin import Style, lazy_pinyin
    from pypinyin.constants import PHRASES_DICT, PINYIN_DICT
    from misaki.zh import ZHG2P
    target = output / "chinese"
    target.mkdir(exist_ok=True)
    cache = {}

    def ipa(value):
        if value not in cache:
            try:
                cache[value] = ZHG2P.py2ipa(value).replace(chr(815), "")
            except ValueError:
                cache[value] = value
        return cache[value]

    characters = {chr(key): ipa(lazy_pinyin(chr(key), style=Style.TONE3, neutral_tone_with_five=True)[0]) for key in PINYIN_DICT}
    phrases = {key: "".join(ipa(value) for value in lazy_pinyin(key, style=Style.TONE3, neutral_tone_with_five=True)) for key in PHRASES_DICT}
    jieba.initialize()
    write_json(target / "lexicon.json.zlib", dict(characters=characters, phrases=phrases,
        frequencies={key:value for key,value in jieba.dt.FREQ.items() if value}, total=jieba.dt.total,
        hmm_start=start_P, hmm_transition=trans_P, hmm_emission=emit_P), compressed=True)
    (target / "NOTICE").write_text("Misaki Mandarin frontend: Apache-2.0. Jieba and pypinyin resources, cn2an normalization and original pinyin-to-IPA transcription: MIT.\n")
    for name in ["JIEBA-LICENSE", "PYPINYIN-LICENSE", "CN2AN-LICENSE"]:
        license_file(target, "chinese", name)


def multilingual(output, checkpoint):
    import numpy as np
    import torch
    target = output / "multilingual"
    target.mkdir(exist_ok=True)
    config = json.loads((checkpoint / "config.json").read_text())
    fields = ["d_ff", "d_kv", "d_model", "num_decoder_layers", "num_heads", "num_layers", "vocab_size",
        "relative_attention_max_distance", "relative_attention_num_buckets", "layer_norm_epsilon",
        "feed_forward_proj", "decoder_start_token_id", "eos_token_id", "pad_token_id"]
    config = {name: config[name] for name in fields}
    config.update(tie_word_embeddings=False, scale_decoder_outputs=False)
    # Preserve the checkpoint's distinct shared and output embeddings directly.
    # No model construction or framework weight-tying policy is needed to export.
    parameters = torch.load(checkpoint / "pytorch_model.bin", weights_only=True, map_location="cpu", mmap=True)
    values, layout = bytearray(), {}
    for name, tensor in parameters.items():
        if name in ["encoder.embed_tokens.weight", "decoder.embed_tokens.weight"]:
            continue
        array = np.ascontiguousarray(tensor.detach().numpy(), dtype="<f4")
        layout[name] = dict(offset=len(values)//4, shape=list(array.shape))
        values.extend(array.tobytes())
    (target / "weights.f32").write_bytes(values)
    write_json(target / "tensors.json", layout)
    write_json(target / "config.json", config)
    for code, package in [("es", "es"), ("fr-FR", "fr"), ("it", "it"), ("pt-BR", "pt")]:
        directory = importlib.resources.files("gruut_lang_" + package)
        database = sqlite3.connect(str(directory / "lexicon.db"))
        words = {}
        for word, phones in database.execute("SELECT word,phonemes FROM word_phonemes ORDER BY pron_order"):
            if word and not word.startswith("!"):
                words.setdefault(word, phones.replace(" ", ""))
        database.close()
        write_json(target / (code + ".json.zlib"), words, compressed=True)
    write_json(target / "hi.json.zlib", {}, compressed=True)
    # Supply the upstream project's MIT LICENSE alongside its downloaded model.
    license_file(target, "multilingual", "LICENSE")
    license_file(target, "multilingual", "GRUUT-LICENSE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--unidic", type=Path, required=True)
    parser.add_argument("--charsiu", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.output.resolve().is_relative_to(root):
        parser.error("Keep generated assets outside the checkout")
    japanese(args.output, args.unidic)
    mandarin(args.output)
    multilingual(args.output, args.charsiu)
