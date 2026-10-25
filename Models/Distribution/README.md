# Publishing runtime bundles

For batchable models, show single-lane (batch size 1) performance separately
from the best measured batched performance, identifying its batch size. Use
matched inputs and warmed medians rather than the fastest individual pass.
Batch sizes are benchmark controls; normal Glade clients use automatic
scheduling.

Publish both RTFx and words per minute (WPM) throughput. RTFx is audio seconds
divided by processing seconds; WPM is a fixed source-word count times 60 divided
by processing seconds. Use reference-transcript words for ASR and supplied-text
words for TTS, so recognition errors or speaking rate do not change the work
count. Record the word-count convention and preserve the exact input/reference.
Do not infer word counts from phonemes or invent segmentation for languages
without a qualified counting convention. For a batch, distinguish aggregate
throughput from a single stream's production rate. Keep preparation, warmup,
file writing and traced timings separate from warmed inference measurements.

Publish runtime configuration and assets, without a separate checksum manifest.
Hugging Face records SHA-256 for LFS/Xet files and Git blob SHA-1 for ordinary
Git files. Clients resolve one snapshot and let SwiftModelHub verify each file
against that snapshot's Hub metadata, including reused downloads.

For a quantized or reduced-precision conversion with a `base_model` entry, set
`base_model_relation: quantized` explicitly in the model card's YAML. The Hub
otherwise infers the relationship and can display these conversions as
fine-tunes. Keep the actual precision and conversion details in the card text;
this metadata does not imply additional training or further quantization of
an already-quantized source. See the
[Hub base-model metadata documentation](https://huggingface.co/docs/hub/model-cards#specifying-a-base-model).

After an authorized upload, verify the local staging directory against the
exact commit returned by the uploader:

```sh
hf cache verify coder543/MODEL --revision UPLOADED_COMMIT --local-dir STAGING
```

Inspect the result and require every uploaded file to be checked successfully.
A staging directory containing only changed files may legitimately omit the
unchanged remote files; verify its checked-file count and investigate checksum
mismatches or unexpected omissions. For a complete repository staging tree,
also use `--fail-on-missing-files --fail-on-extra-files`.

The uploader hashes content for its commit identities. This additional check
compares local content with the published snapshot and requires neither a
second weight download nor a public checksum manifest. Keep the result with
local qualification evidence. Local transfer/experiment inventories remain
useful for device-copy verification, but are not runtime distribution files.

Optional language groups list the files required by the runtime, with their
expected byte sizes. Exclude `README.md` from these groups: documentation changes
must not invalidate an otherwise unchanged model download. Generate Kokoro's
groups with `languages.py`, and Pocket's with `Models/Pocket/package-languages.py`.
