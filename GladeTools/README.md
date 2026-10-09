# GladeTools

Shared application support for [GladeDemo](../GladeDemo) and
[GladeCLI](../GladeCLI): the model catalog, host-owned SwiftModelHub downloads,
runtime factories, benchmark selection, bounded audio output, and curated voice
resources. Glade itself has no model-downloader dependency.

Download roots are supplied by the host. Bundles follow current Hugging Face
`main`, resolve one snapshot per transfer, verify files, and replace one model
only after validation. Runtime metadata is read from the downloaded bundle.
No publisher-specific App Group is required.

```sh
swift test --package-path GladeTools -c release --no-parallel --jobs 4
```

These tests are model-free and cover profile selection, transactional model
publication, voice resource identity, argument parsing, option validation, and
median pass selection. Run builds/tests/model measurements sequentially.
