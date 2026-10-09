#!/usr/bin/env python3
"""Export the complete permissive Kokoro text frontend and qualification data.

Use a venv with misaki[en]==0.9.4, spaCy 3.8 and en_core_web_sm 3.8.0.
Weights and generated model fixtures belong outside the Git checkout.
"""
import argparse
import functools
import importlib.resources
import json
import zlib
from pathlib import Path

import numpy as np
import spacy
from safetensors.numpy import load_file


def export(output, fallback):
    output.mkdir(parents=True, exist_ok=True)
    nlp = spacy.load("en_core_web_sm", enable=["tok2vec", "tagger"])
    tensors = {}
    weights = bytearray()

    def add(name, value):
        value = np.ascontiguousarray(value, dtype="<f4")
        tensors[name] = {"offset": len(weights) // 4, "shape": list(value.shape)}
        weights.extend(value.tobytes())

    models = list(nlp.get_pipe("tok2vec").model.walk())
    embeddings = [m for m in models if m.name == "hashembed"]
    maxouts = [m for m in models if m.name == "maxout"]
    norms = [m for m in models if m.name == "layernorm"]
    assert len(embeddings) == 6 and len(maxouts) == len(norms) == 5
    for i, model in enumerate(embeddings):
        add(f"pos.embed.{i}", model.get_param("E"))
    for i, (model, norm) in enumerate(zip(maxouts, norms)):
        for param in ("W", "b"):
            add(f"pos.maxout.{i}.{param}", model.get_param(param))
        for param in ("G", "b"):
            add(f"pos.norm.{i}.{param}", norm.get_param(param))
    scorer = next(m for m in nlp.get_pipe("tagger").model.walk() if m.name == "softmax")
    add("pos.head.W", scorer.get_param("W"))
    add("pos.head.b", scorer.get_param("b"))
    for name, array in load_file(str(fallback / "model.safetensors")).items():
        add("bart." + name, array)
    (output / "weights.f32").write_bytes(weights)
    (output / "tensors.json").write_text(json.dumps(tensors, separators=(",", ":")))
    tokenizer = nlp.tokenizer

    def pattern(name):
        callback = getattr(tokenizer, name)
        return callback.__self__.pattern if callback is not None else None

    rules = {}
    for text, values in tokenizer.rules.items():
        rules[text] = [{spacy.attrs.NAMES[key].lower(): value for key, value in token.items()} for token in values]
    norm_strings, norm_hashes = {}, {}
    def collect_norms(function):
        if not isinstance(function, functools.partial):
            return
        collect_norms(function.args[0])
        for table in function.args[1]:
            for key, value in table.items():
                (norm_strings if isinstance(key, str) else norm_hashes)[str(key)] = value
    collect_norms(nlp.vocab.lex_attr_getters[spacy.attrs.NORM])
    config = {
        "format": "misaki-v1",
        "misaki_version": "0.9.4",
        "spacy_model": "en_core_web_sm-3.8.0",
        "pos_labels": list(nlp.get_pipe("tagger").labels),
        "hash_seeds": [m.attrs["seed"] for m in embeddings],
        "tokenizer": {"prefix": pattern("prefix_search"), "suffix": pattern("suffix_search"),
            "infix": pattern("infix_finditer"), "url": pattern("url_match"),
            "token_match": pattern("token_match"), "exceptions": rules,
            "norm_exceptions": norm_strings, "norm_hash_exceptions": norm_hashes,
            "string_ids": {name: i for i, name in enumerate(spacy.symbols.NAMES)}},
        "bart": json.loads((fallback / "config.json").read_text()),
    }
    (output / "metadata.json").write_text(json.dumps(config, ensure_ascii=False, separators=(",", ":")))
    from misaki import data
    for name in ("us_gold.json", "us_silver.json", "gb_gold.json", "gb_silver.json"):
        raw = importlib.resources.files(data).joinpath(name).read_bytes()
        (output / name).write_bytes(raw)
        (output / (name+".zlib")).write_bytes(zlib.compress(raw,9)[2:-4])
    model = importlib.resources.files("en_core_web_sm").joinpath("en_core_web_sm-3.8.0")
    (output / "SPACY-LICENSE").write_bytes(model.joinpath("LICENSE").read_bytes())
    (output / "SPACY-SOURCES").write_bytes(model.joinpath("LICENSES_SOURCES").read_bytes())
    print(f"Exported {len(tensors)} tensors, {len(weights):,} bytes; {len(rules)} tokenizer exceptions")
    return nlp, embeddings


def fixtures(output, nlp, embeddings):
    texts = [
        "Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade.",
        "The apple and the pear are on a table.",
        "I record a record. The wind will wind the clock.",
        "I read the book yesterday. Please read it tomorrow.",
        "I can't believe he won't come. I’m sure we cannot wait.",
        "She used to live here. The used car was sold.",
        "At 9:30 a.m., Dr. Smith paid $12.50 for three apples.",
        "The API uses HTTP, NASA uses rockets, and the U.S. has 50 states.",
        "This is the 21st day of 2026, not the 22nd.",
        "A  B\nC\tD — “Hello!” (Really?)",
        "https://example.org?q=1 is a link. Email me@example.org.",
        "CamelCase, out-of-dictionary, naïve, café, and résumé.",
        "[Misaki](/misˈɑki/) is a G2P engine for [Kokoro](/kˈOkəɹO/).",
        "We paid £200 and €150. It cost 3.5% more.",
        "The grade is A. A person named Bea will help.",
    ]
    ops = embeddings[0].ops
    records = []
    columns = ["NORM", "PREFIX", "SUFFIX", "SHAPE", "SPACY", "IS_SPACE"]
    for text in texts:
        doc = nlp(text)
        features = doc.to_array(columns)
        keys = [ops.hash(np.ascontiguousarray(features[:, i]), m.attrs["seed"]) % m.get_param("E").shape[0]
            for i, m in enumerate(embeddings)]
        records.append({"text": text, "tokens": [
            {"text": t.text, "whitespace": t.whitespace_, "tag": t.tag_, "norm": t.norm_,
             "features": [str(int(x)) for x in features[j]],
             "buckets": [k[j].tolist() for k in keys]}
            for j, t in enumerate(doc)]})
    (output / "pos-fixtures.json").write_text(json.dumps(records, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fallback", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.output.resolve().is_relative_to(root):
        parser.error("Keep generated weights outside the Git checkout")
    nlp, embeddings = export(args.output, args.fallback)
    fixtures(args.output, nlp, embeddings)
