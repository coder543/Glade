"""Independent pinned Transformers oracle for Qwen3 ForcedAligner.

Use the isolated Transformers source checkout recorded below. Keep audio,
transcripts and generated fixtures outside the repository.
"""
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoProcessor

REPOSITORY = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
REVISION = "c07281df297b9905d24a508279258cccf987a064"
TRANSFORMERS_REVISION = "07338b6c74a578868368e6e549dea83414e4b8cb"


def load(checkpoint: Path, dtype=torch.float32, device="cpu"):
    processor = AutoProcessor.from_pretrained(checkpoint)
    model = AutoModelForTokenClassification.from_pretrained(
        checkpoint, dtype=dtype, attn_implementation="sdpa"
    ).to(device).eval()
    model.config.text_config.use_cache = False
    return model, processor


def inputs(processor, pcm, transcript, language="English"):
    return processor.prepare_forced_aligner_inputs(
        audio=pcm, transcript=transcript, language=language
    )


def relative_rms(actual, expected):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    return float(torch.linalg.vector_norm(actual.float() - expected.float()) /
                 torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))
