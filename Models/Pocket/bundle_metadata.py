"""Pocket voice metadata preserved during authoring and distribution."""

VOICE_ENCODER_GEOMETRY = dict(
    samples_per_call=15360, positions_per_call=128,
    latents_per_call=8, context_capacity=256,
)


def preserve_example_voices(metadata, previous, directory):
    """Keep same-checkpoint curated prefixes across a partial graph export."""
    examples = previous.get("example_voices", {})
    if not examples:
        return
    voices = [voice for voice in previous["voices"] if voice in examples]
    if len(voices) != len(examples) or len(set(voices)) != len(voices):
        raise ValueError("Curated voice inventory is inconsistent")
    for voice in voices:
        if voice in metadata["voices"]:
            raise ValueError(f"Curated voice collides with an official preset: {voice}")
        if not isinstance(voice, str) or not voice or not all(
            character.isalnum() or character in "_-" for character in voice
        ):
            raise ValueError("Invalid curated voice identifier")
        prefix = previous["voice_prefix_positions"].get(voice)
        if type(prefix) is not int or not 0 < prefix < metadata["context_capacity"]:
            raise ValueError(f"Invalid curated voice prefix length: {voice}")
        expected = metadata["layers"] * metadata["kv_heads"] * prefix * metadata["head_dimension"] * 2
        for part in ("keys", "values"):
            file = directory / f"{voice}-{part}.f16"
            if not file.is_file() or file.stat().st_size != expected:
                raise ValueError(f"Curated voice prefix geometry differs: {voice}/{part}")
        example = examples[voice]
        if not isinstance(example, dict) or any(
            not isinstance(example.get(key), str) or not example[key]
            for key in ("name", "attribution", "license", "source")
        ):
            raise ValueError(f"Curated voice attribution is incomplete: {voice}")
        metadata["voices"].append(voice)
        metadata["voice_prefix_positions"][voice] = prefix
        metadata.setdefault("example_voices", {})[voice] = dict(example)


def write_notice(directory, metadata):
    lines = [
        "Pocket TTS weights, tokenizer and official preset conditioning: Kyutai, CC BY 4.0.",
        "https://huggingface.co/kyutai/pocket-tts",
        "Conversion changes the inference representation of the original weights.",
        "Original Pocket implementation: Kyutai, MIT.",
        "https://github.com/kyutai-labs/pocket-tts",
        "",
        "Official voice conditioning:",
    ]
    credits = {
        "alba": "Alba MacKenna, CC BY 4.0 reference recording",
        "anna": "VCTK speaker p228, CC BY 4.0 reference recording",
    }
    examples = metadata.get("example_voices", {})
    for voice in metadata["voices"]:
        if voice in examples:
            continue
        credit = credits.get(voice, "official Kyutai preset")
        lines += [
            f"{voice}: {credit}.",
            f"https://huggingface.co/kyutai/pocket-tts/blob/{metadata['revision']}/"
            f"languages/{metadata['variant']}/embeddings/{voice}.safetensors",
        ]
    if examples:
        lines += ["", "Additional example voice conditioning:"]
        for voice in metadata["voices"]:
            if voice not in examples:
                continue
            example = examples[voice]
            lines += [
                f"{example['name']}: {example['attribution']}",
                f"License: {example['license']}.",
                example["source"],
                "The audio was encoded into model-specific conditioning states.",
                "",
            ]
    (directory / "NOTICE").write_text("\n".join(lines).rstrip() + "\n")
