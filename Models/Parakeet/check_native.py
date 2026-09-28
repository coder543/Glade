"""Compare a single native diagnostic chunk to the export's FP32 fixtures."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--diagnostics',type=Path,required=True)
    p.add_argument('--result',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    ref=json.loads((a.source/'reference.json').read_text())
    result=json.loads(a.result.read_text())
    assert len(result['chunks'])==1 and result['chunks'][0]['sample_count']==ref['fixture_samples']
    features=np.fromfile(a.diagnostics/'features.f32',np.float32)
    expected_features=np.fromfile(a.source/'reference-features.f32',np.float32)
    assert features.shape==expected_features.shape and np.isfinite(features).all()
    feature_error=float(np.max(np.abs(features-expected_features)))
    assert feature_error<.0005,feature_error
    subsampling_path=a.diagnostics/'subsampling.f32'
    if subsampling_path.exists():
        subsampling=np.fromfile(subsampling_path,np.float32)
        assert np.isfinite(subsampling).all(), (
            'nonfinite native subsampling values', int((~np.isfinite(subsampling)).sum()))
    expected=np.fromfile(a.source/'reference-encoder.f32',np.float32).reshape(-1,640)
    encoded=np.fromfile(a.diagnostics/'encoder.f32',np.float32).reshape(640,-1).T[:len(expected)]
    assert np.isfinite(encoded).all() and encoded.shape==expected.shape
    error=float(np.linalg.norm(encoded-expected)/np.linalg.norm(expected))
    assert error<.05,error
    tokens=result['runs'][0]['token_ids'][0]
    report=dict(repository=result['repository'],revision=result['revision'],
        samples=ref['fixture_samples'],frontend_max_absolute_error=feature_error,
        encoder_relative_rms=error,token_parity=tokens==ref['token_ids'],
        reference_text=ref['text'],native_text=result['runs'][0]['text'],
        native_tokens_above_fp16_exact_integer_range=sum(t>2048 for t in tokens),
        native_odd_tokens_above_fp16_exact_integer_range=sum(t>2048 and t%2==1 for t in tokens),
        note='Numerical fixture check, separate from uninstrumented performance and full-recording WER.')
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
