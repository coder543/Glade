"""Exercise the original Tiny generation loop with model-free deterministic fakes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    import torch
    from transformers import PreTrainedTokenizerFast
    from ming_tiny.modeling_lingv3_tts import LingV3TTSForConditionalGeneration as Original

    config = json.loads((args.checkpoint / "config.json").read_text())
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.checkpoint, local_files_only=True)

    class Fake:
        # Invoke the actual source methods, replacing only learned computation.
        generate_speech = Original.generate_speech
        build_tts_prompt_ids = Original.build_tts_prompt_ids
        validate_tts_tokenizer = Original.validate_tts_tokenizer

        def __init__(self, positive_after=0, stop_logit=10.0):
            self.config = SimpleNamespace(
                tts_config=config["tts_config"],
                llm_config=SimpleNamespace(eos_token_id=config["llm_config"]["eos_token_id"]))
            self.sample_calls = 0
            self.feedback_calls = 0
            self.histories = []
            self.positive_after = positive_after
            self.stop_logit = stop_logit
            self.flowloss = SimpleNamespace(sample=self.sample)
            self.audio = SimpleNamespace(infer_from_latent=lambda latents: latents[..., 0])

        def parameters(self):
            yield torch.zeros(1)

        def get_input_embeddings(self):
            return lambda ids: torch.zeros(*ids.shape, 1536)

        def model(self, **kwargs):
            return SimpleNamespace(hidden_states=[torch.zeros_like(kwargs["inputs_embeds"])],
                                   past_key_values=None)

        def sample(self, hidden, history, **kwargs):
            self.histories.append(float(history[0, -1, 0]))
            self.sample_calls += 1
            return torch.full((1, 1, 64), float(self.sample_calls))

        def linear_proj_audio(self, latents):
            self.feedback_calls += 1
            return torch.zeros(1, 1, 1536)

        def stop_head(self, hidden):
            logit = self.stop_logit if self.sample_calls >= self.positive_after else -10.0
            return torch.tensor([[[0.0, logit]]])

    cases = [
        dict(name="released-default", minimum=None, maximum=None, positive_after=0,
             logit=10.0, expected_frames=13, expected_stopped=True),
        dict(name="zero-minimum-still-emits-one", minimum=0, maximum=2, positive_after=0,
             logit=10.0, expected_frames=1, expected_stopped=True),
        dict(name="four-means-four", minimum=4, maximum=9, positive_after=0,
             logit=10.0, expected_frames=4, expected_stopped=True),
        dict(name="stop-at-maximum", minimum=13, maximum=13, positive_after=0,
             logit=10.0, expected_frames=13, expected_stopped=True),
        dict(name="threshold-is-strict", minimum=1, maximum=3, positive_after=0,
             logit=0.0, expected_frames=3, expected_stopped=False),
        dict(name="later-positive-stop", minimum=13, maximum=25, positive_after=18,
             logit=10.0, expected_frames=18, expected_stopped=True),
        dict(name="runout", minimum=0, maximum=3, positive_after=0,
             logit=-10.0, expected_frames=3, expected_stopped=False),
    ]
    for case in cases:
        fake = Fake(case["positive_after"], case["logit"])
        result = fake.generate_speech(
            tokenizer, "Hello.", None, speaker_slot=True, mute_speaker=True,
            min_decode_steps=case["minimum"], max_decode_steps=case["maximum"])
        count = result.latents.shape[1]
        assert count == case["expected_frames"] and result.stopped == case["expected_stopped"]
        assert fake.sample_calls == fake.feedback_calls == count
        assert fake.histories == list(range(count))
        assert float(result.latents[0, -1, 0]) == count
        case.update(emitted_frames=count, stopped=result.stopped,
                    terminal_latent_value=float(result.latents[0, -1, 0]),
                    stop_probabilities=result.stop_probabilities,
                    feedback_calls=fake.feedback_calls, history_values=fake.histories)
    source = args.source / "ming_tiny/modeling_lingv3_tts.py"
    args.output.write_text(json.dumps(dict(
        source_revision="e999c39fa676722aaa9ea29b5aa19a90525b271f",
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        purpose="Model-free original control-flow verification; fake numerical outputs are not model quality evidence.",
        decode_alignment="old_shift", cases=cases), indent=2) + "\n")
    print(json.dumps([{key: row[key] for key in ("name", "emitted_frames", "stopped")} for row in cases]))


if __name__ == "__main__":
    main()
