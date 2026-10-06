"""Replay real-audio source fixtures through the experimental Core ML graphs.

This explicitly compiles/loads/predicts real models. Coordinate execution with
other model measurements and builds. It measures conversion agreement, not DER.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def comparison(actual, expected):
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    delta = actual.astype(np.float64)-expected.astype(np.float64)
    return dict(relative_rms=float(np.linalg.norm(delta)/max(np.linalg.norm(expected.astype(np.float64)), 1e-12)),
                mean_absolute_error=float(np.abs(delta).mean()), max_absolute_error=float(np.abs(delta).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--fixture', type=int, action='append', help='Fixture indices; default all exported fixtures')
    parser.add_argument('--compute-units', choices=['cpu-only', 'cpu-ne'], default='cpu-only')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import coremltools as ct
    metadata = json.loads((args.bundle/'metadata.json').read_text())
    reference = json.loads((args.bundle/'reference.json').read_text())
    capacity, embedding_capacity = metadata['encoder_capacity'], metadata['embedding_capacity']
    units = ct.ComputeUnit.CPU_ONLY if args.compute_units == 'cpu-only' else ct.ComputeUnit.CPU_AND_NE
    embedding = ct.models.MLModel(str(args.bundle/'embedding.mlpackage'), compute_units=units)
    encoder = ct.models.MLModel(str(args.bundle/'encoder.mlpackage'), compute_units=units)
    rows = []
    for fixture in reference['fixtures']:
        index = fixture['index']
        if args.fixture is not None and index not in args.fixture:
            continue
        directory = args.bundle/'fixtures'/str(index)
        count, embedding_count = fixture['valid_positions'], fixture['embedding_positions']
        stacked = np.fromfile(directory/'stacked.f32', dtype='<f4').reshape(1,1024,1,embedding_capacity).astype(np.float16)
        actual_embedding = embedding.predict({'stacked': stacked})['hidden'].astype(np.float32)
        actual_embedding = actual_embedding.transpose(0,3,2,1).reshape(-1,512)[:embedding_count]
        expected_embedding = np.fromfile(directory/'projected.f32', dtype='<f4').reshape(-1,512)
        hidden = np.fromfile(directory/'hidden.f32', dtype='<f4').reshape(1,512,1,capacity).astype(np.float16)
        valid = np.fromfile(directory/'valid.f32', dtype='<f4').reshape(1,1,1,capacity).astype(np.float16)
        actual = encoder.predict({'hidden': hidden, 'valid': valid})['logits'].astype(np.float32)
        assert actual.shape == (1,8,8,capacity), actual.shape
        actual = actual.transpose(0,3,2,1).reshape(-1,8)[:count*8]
        expected = np.fromfile(directory/'logits.f32', dtype='<f4').reshape(-1,8)
        probability = 1/(1+np.exp(-actual.astype(np.float64)))
        target_probability = 1/(1+np.exp(-expected.astype(np.float64)))
        row = dict(index=index, valid_positions=count, compressed=fixture['compressed'],
            authoring_source_relative_rms=fixture['source_relative_rms'],
            embedding=comparison(actual_embedding, expected_embedding), logits=comparison(actual,expected),
            probabilities=comparison(probability, target_probability),
            active_disagreement_0_5=float(((probability>0.5)!=(target_probability>0.5)).mean()))
        rows.append(row)
        print(json.dumps(row), flush=True)
    assert rows, 'No matching fixtures'
    report = dict(repository=metadata['repository'], revision=metadata['revision'], profile=metadata['profile'],
        precision=metadata['precision'], compute_units=args.compute_units, coremltools=ct.__version__, fixtures=rows,
        scope='Fixed source-generated embeddings and logits across cache states. Does not validate recursive cache drift or human diarization quality.')
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
