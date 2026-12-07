# Cohere Transcribe 2.0

The full and Nano checkpoints share the same runtime. Nano uses W8A16 encoder
and decoder weights. The full model keeps its encoder in FP16 and uses W8A16 for
the decoder. Both bundles contain FP16 timestamp and word-boundary heads and the
two upstream BPE tokenizers. The six-token prompt selects verbatim or clean
transcription and a language hint or automatic detection. The decoder uses the
upstream greedy policy and supports batches of up to four audio chunks.

Use the pinned upstream revisions in [export.py](export.py). Set up a Python
virtual environment with Core AI authoring, coreai-torch, coreai-opt, PyTorch,
SoundFile, and the Cohere ASR v2 Transformers implementation
([conversion revision](https://github.com/huggingface/transformers/commit/bce29c3285aadcfdd97f54a25133487f36c08312)).
Download the complete checkpoint, including its processor and alignment
tokenizer. Use a 16 kHz mono WAV from its published tests for the encoder
comparison.

```sh
python Models/CohereV2/export.py --model nano --checkpoint "$checkpoint" \
  --output "$export_dir" --audio "$fixture"
```

Use `--model full` with the larger checkpoint. Add the Apache 2.0 license and a
notice identifying the checkpoint revision and conversion before packaging.
[The distribution packager](../Distribution/package.py) strips source-location
metadata and verifies the portable Core AI assets without changing signatures
or operation statistics.

```sh
python Models/Distribution/package.py --source "$export_dir" --output "$bundle"
swift run -c release cohere-coreai-bench --model "$bundle" --audio "$fixture" \
  --language en --style verbatim --output "$report"
```
