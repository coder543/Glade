"""Regenerate a model-free source-cache oracle; no checkpoint is loaded.

The Swift test hashes frame IDs selected across FIFO overflow, multiple speaker
cache compressions and overlapping speaker activity. Run with pinned Transformers.
"""
import hashlib
import json
import numpy as np
import torch
from transformers.models.nemotron3_diarization.configuration_nemotron3_diarization import Nemotron3DiarizationStreamingConfig
from transformers.models.nemotron3_diarization.modeling_nemotron3_diarization import Nemotron3DiarizationSpeakerCache

torch.set_num_threads(1)
result = {}
for chunk in [32, 128]:
    config = Nemotron3DiarizationStreamingConfig(fifo_length=40, speaker_cache_update_period=40)
    cache = Nemotron3DiarizationSpeakerCache(config)
    silence = torch.full((512,), -1.)
    hashes = []
    for step in range(14):
        ids = torch.arange(step*chunk, (step+1)*chunk+4, dtype=torch.float32)
        new = ids[None, :, None].expand(1, -1, 512).clone()
        data = torch.cat([cache.get_embeds(new), new], 1)
        indices = data[0, :, 0].to(torch.int64)
        logits = (((indices[:, None]+2)*1103515245 +
                   (torch.arange(8)[None, :]+1)*12345 + step*2654435761) % 65521).float()/8192-4
        logits = logits[:, None, :].expand(-1, 8, -1).reshape(1, -1, 8).contiguous()
        cache.update(data, logits, silence, chunk)
        ids = torch.cat([cache.embeds[:, :cache.num_cache_frames], cache.fifo[:, :cache.num_fifo_frames]], 1)[0, :, 0]
        hashes.append(hashlib.sha256(ids.to(torch.int32).numpy().astype('<i4').tobytes()).hexdigest())
    result[str(chunk)] = hashes
print(json.dumps(result, indent=2))
