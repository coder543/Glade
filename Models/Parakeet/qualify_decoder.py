"""Independent recurrent/joint parity for each checkpoint, before native tests."""
import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from reference import load, identity, vocabulary
from export_decoder import BatchedStep

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(543)
    model, _ = load(a.checkpoint)
    size = model.config.vocab_size
    batch = 16
    module = BatchedStep(model).eval()
    previous = torch.arange(batch)*(size-1)//(batch-1)
    h = torch.randn(2, batch, 640)*.1
    c = torch.randn_like(h)*.1
    pred = torch.randn(batch, 640)*.1
    enc = torch.randn(batch, 640)*.1
    recurrent_error = 0.
    decisions = []
    for step in range(12):
        update = torch.ones(batch, 1) if step == 0 else (torch.arange(batch)%3 != step%3).float()[:, None]
        embedding = model.decoder.embedding(previous[:, None])
        y, (next_h, next_c) = model.decoder.lstm(embedding, (h, c))
        expected_prediction = model.decoder.decoder_projector(y[:, 0])*update+pred*(1-update)
        next_h = next_h*update[None]+h*(1-update[None])
        next_c = next_c*update[None]+c*(1-update[None])
        logits = model.joint(expected_prediction[:, None], enc[:, None])[:, 0]
        expected_token = logits[:, :size].argmax(-1)
        expected_duration = logits[:, size:].argmax(-1)
        gates = F.linear(embedding[:, 0], model.decoder.lstm.weight_ih_l0,
                         model.decoder.lstm.bias_ih_l0+model.decoder.lstm.bias_hh_l0)
        def pack(x): return x.T[None, :, None, :]
        actual = module(pack(gates), pack(h.transpose(0, 1).flatten(1)),
                        pack(c.transpose(0, 1).flatten(1)), pack(pred), pack(enc), pack(update))
        for observed, expected in zip(actual[:3], [next_h.transpose(0, 1).flatten(1),
                                                   next_c.transpose(0, 1).flatten(1), expected_prediction]):
            difference = float((observed-pack(expected)).abs().max())
            recurrent_error = max(recurrent_error, difference)
            torch.testing.assert_close(observed, pack(expected), rtol=1e-4, atol=2e-5)
        actual_token = actual[3].reshape(-1, batch)
        if size > 2048: actual_token = actual_token[0]*2048+actual_token[1]
        else: actual_token = actual_token[0]
        assert torch.equal(actual_token.long(), expected_token)
        assert torch.equal(actual[4].flatten().long(), expected_duration)
        decisions.extend(actual_token.int().tolist())
        h, c, pred, previous = next_h, next_c, expected_prediction, expected_token
    # The pair representation covers every ID, including nonrepresentable odd
    # FP16 global IDs and blank. No network inference is needed for this proof.
    ids = torch.arange(size)
    parts, local = (ids//2048).half(), (ids%2048).half()
    assert torch.equal(parts.long()*2048+local.long(), ids)
    sp = vocabulary(a.checkpoint)
    assert not any(sp.is_byte(i) for i in range(len(sp))), 'byte fallback needs an explicit host tokenizer'
    pieces = [' ⁇ ' if sp.is_unknown(i) else '' if sp.is_control(i) else sp.id_to_piece(i) for i in range(len(sp))]
    for _ in range(100):
        ids = torch.randint(0, len(sp), (32,)).tolist()
        host = ''.join(pieces[i] for i in ids).replace('▁', ' ').strip()
        assert host == sp.decode(ids).strip(), (host, sp.decode(ids))
    report = dict(repository=identity(model)[0], revision=identity(model)[1], vocabulary_size=size,
        blank_id=size-1, recurrent_joint_calls=12, lanes=batch,
        max_absolute_recurrent_error=recurrent_error,
        fp32_token_duration_parity=True, lossless_fp16_id_pairs_checked=size,
        tokenizer_random_sequences_checked=100, byte_fallback=False,
        note='Native W8A16/FP16 parity, accuracy and placement are separate checks.')
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))

if __name__ == '__main__': main()
