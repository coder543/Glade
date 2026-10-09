# Misaki

Kokoro supplies all eight upstream languages, with separate American and British
English profiles, and all 54 original voices. Glade implements its text pipeline
in Swift without a Python runtime. The frontend is part of the model distribution.
Paradee uses the American English path for its single trained voice.

English uses original Misaki lexical processing, trained spaCy tokenization/POS,
and the original American English BART fallback. Japanese ports Cutlet with
BSD-licensed MeCab/UniDic; Mandarin ports normalization, Jieba segmentation and
pypinyin phrase readings. The other languages and British OOV words use
permissive pronunciation data and native Charsiu ByT5 inference, with IPA mapped
to Kokoro's alphabet. This backend needs its own speech-quality qualification;
it is not claimed to reproduce the upstream backend byte for byte.

Ordinary text is phonemized in context before partitioning with Kokoro's
punctuation waterfall. The planner preserves those resolved pronunciations when
cutting at the bundle's phoneme capacity. Explicit phoneme input remains available
for controlled backend measurements.

## Export

Use an isolated authoring environment with `misaki[en]==0.9.4`, spaCy 3.8,
`en_core_web_sm==3.8.0`, and the original
[BART fallback](https://huggingface.co/PeterReid/graphemes_to_phonemes_en_us).

```sh
python Models/Misaki/export-misaki.py \
  --fallback /path/to/original-bart --output /path/to/misaki
python Models/Misaki/export-multilingual.py \
  --unidic /path/to/unidic-3.1.0 --charsiu /path/to/original-charsiu \
  --output /path/to/misaki
python Models/Misaki/qualify-reference.py --help
python Models/Kokoro/export.py --help
python Models/Paradee/export.py --help
```

Both model exporters require `--misaki /path/to/misaki`. They copy the frontend
into `frontend/` and publish a required reference in `metadata.json`. The trained
English parameters occupy 9.3 MB; compressed US lexicons occupy 1.4 MB. Japanese
ships losslessly compressed dictionaries and expands them into a disposable,
memory-mapped cache on first use. The packaged frontend includes configuration
and license notices. Authoring
fixtures and uncompressed dictionaries are not distributed.

## Qualification

`qualify-reference.py` invokes original Python Misaki and Kokoro chunk planning
to produce external reference fixtures. Explicit Swift qualification checks
tokenization, whitespace, feature hashes, Penn tags, fallback numerical output
and token IDs, final phonemes, and chunk boundaries. The current qualification
covers 30 inputs, including the complete Moon-speech transcript, contractions,
homographs, currencies, numerals, acronyms, overrides, and fallback words.

```sh
GLADE_RUN_MISAKI_REFERENCE_TESTS=1 \
GLADE_RUN_MISAKI_MULTILINGUAL_REFERENCE_TESTS=1 \
GLADE_MISAKI_DIRECTORY=/path/to/misaki \
swift test -c release --no-parallel --jobs 4 --filter misaki
```

Routine tests do not load trained models. Headline TTS benchmarks start from
ordinary text and include this frontend and chunk planning. Explicit phoneme
controls are labeled as backend measurements. Initial model preparation is
reported separately.
