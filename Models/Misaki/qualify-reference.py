#!/usr/bin/env python3
"""Generate golden outputs with original Misaki, spaCy and BART, on CPU."""
import argparse
import json
import sys
from pathlib import Path
import torch
from transformers import BartForConditionalGeneration
from misaki import en


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", type=Path, required=True)
    parser.add_argument("--fallback", type=Path, required=True)
    parser.add_argument("--text-file",type=Path)
    args = parser.parse_args()
    model = BartForConditionalGeneration.from_pretrained(args.fallback).cpu().eval()
    graphemes = {g:i for i,g in enumerate(model.config.grapheme_chars)}
    phonemes = {i:p for i,p in enumerate(model.config.phoneme_chars)}

    def infer(word):
        source = [1] + [graphemes.get(g,3) for g in word] + [2]
        with torch.inference_mode():
            ids = model.generate(torch.tensor([source]))[0].tolist()
        return "".join(phonemes[i] for i in ids if i > 3),ids

    class Fallback:
        def __call__(self, token):
            return infer(token.text)[0],1

    g2p = en.G2P(british=False,trf=False,fallback=Fallback(),unk="")
    references = []
    records = json.loads((args.frontend / "pos-fixtures.json").read_text())
    if args.text_file:
        records.append({"text":args.text_file.read_text()})
    records += [{"text":text} for text in [
        "The lead pipe will lead us to the entrance. I will present the present.",
        "She made an elaborate bow, then put down the bow and arrow.",
        "They refuse to collect the refuse. The wound will heal if it is wound carefully.",
        "I object to the object on the table. Please produce the fresh produce.",
        "The project will project a large image. The bass swims below the bass drum.",
        "I live nearby, and this is a live performance. It took a minute to inspect the minute details.",
        "Room 007 is upstairs. Call 555-0123 or use HTTP2 and IPv6.",
        "It cost $0.05, £12.50, and €100. We gained 3.25%.",
        "On January 21st, 2001, the clock struck 12:45 p.m.",
        "Don't, can't, won't, we're, you've, they'd, I'll, and John's.",
        "Walked, wanted, added, passes, brushes, writing, getting, and running.",
        "She said, ‘A gentle breeze,’ then asked, “Are you ready?”",
        "[Quiet](-2) words and [LOUD](2) words are followed by [natural](0.5) words.",
        "The display reads [number](#an#) and [one hundred and five](0).",
    ]]
    for record in records:
        text = record["text"]
        result,tokens = g2p(text)
        references.append({"text":text,"phonemes":result,"tokens":[
            {"text":t.text,"tag":t.tag,"whitespace":t.whitespace,"phonemes":t.phonemes,"rating":t._.rating}
            for t in tokens]})
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Kokoro"))
    from upstream import quiet_pipeline
    pipeline = quiet_pipeline(g2p)
    chunk_plans = []
    for record in references:
        chunk_plans.append({"text":record["text"],"chunks":[{"text":row.graphemes,"phonemes":row.phonemes} for row in pipeline(record["text"])]})
    (args.frontend / "chunk-fixtures.json").write_text(json.dumps(chunk_plans,ensure_ascii=False,indent=2))
    (args.frontend / "g2p-fixtures.json").write_text(json.dumps(references,ensure_ascii=False,indent=2))
    words = ["Glade","phonemization","SwiftUI","zebrotron","quokkaish","Murmuration","neurodivergently","AcmeCorp","Zyxquix","foobarbaz","AI","rendezvous","naïve"]
    references = []
    for word in words:
        sound,ids = infer(word)
        source = [1]+[graphemes.get(g,3) for g in word]+[2]
        with torch.inference_mode():
            result = model(input_ids=torch.tensor([source]),decoder_input_ids=torch.tensor([[1]]))
        references.append({"word":word,"phonemes":sound,"ids":ids,
            "encoder":result.encoder_last_hidden_state.flatten().tolist(),"first_logits":result.logits[0,0].tolist()})
    (args.frontend / "bart-fixtures.json").write_text(json.dumps(references,ensure_ascii=False,indent=2))
    print("Generated",len(references),"BART references and",len(json.loads((args.frontend / "g2p-fixtures.json").read_text())),"complete frontend references")


if __name__ == "__main__":
    main()
