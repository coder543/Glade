# Publishing runtime bundles

Publish runtime configuration and assets, without a separate checksum manifest.
Hugging Face records SHA-256 for LFS/Xet files and Git blob SHA-1 for ordinary
Git files. Clients resolve one snapshot and let SwiftModelHub verify each file
against that snapshot's Hub metadata, including reused downloads.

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
