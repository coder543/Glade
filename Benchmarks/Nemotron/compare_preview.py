"""Verify dual-preview authority, six-to-one scheduling and catch-up exclusion."""
import argparse
import json
from pathlib import Path
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('quality', type=Path)
    p.add_argument('dual', type=Path)
    a = p.parse_args()
    quality, dual = [json.loads(path.read_text()) for path in [a.quality,a.dual]]
    assert quality['sample_count'] == dual['sample_count']
    expected = quality['runs'][-1]
    for run in dual['runs']:
        for field in ['token_ids','token_frames','encoder_updates','samples_received']:
            assert run[field] == expected[field], field
        for actual, reference in zip(run['quality_history'], expected['quality_history'], strict=True):
            for field in ['tokenHash','frameHash','tokenCount','samplesReceived','encoderUpdates']:
                assert actual[field] == reference[field], (field,actual['encoderUpdates'])
        history = run['preview_history']
        previous_quality = previous_preview = 0
        for update in history:
            tokens,committed = update['previewTokens'],update['qualityTokens']
            assert tokens >= committed
            q, n = update['qualityUpdates'], update['previewUpdates']
            if q > previous_quality:
                assert tokens == committed
                assert n == previous_preview, 'seventh preview call'
            assert 0 <= n-previous_preview <= 1, 'preview replayed a backlog'
            if dual['catch_up_range'] != 'none':
                begin,end = map(float,dual['catch_up_range'].split(':'))
                start = (update['samplesReceived']-dual['delivery_samples'])/16000
                if begin <= start < end:
                    assert n == previous_preview, 'preview ran during catch-up'
                    assert tokens == committed
            previous_quality,previous_preview = q,n
    measured = [r for r in dual['runs'] if not r['warmup']]
    stages = measured[-1]['stages']
    print('Every authoritative update and final token/frame matches quality-only.')
    print('Quality boundaries skip preview; catch-up has no preview work.')
    print('Quality seconds',statistics.median(r['processing_seconds'] for r in quality['runs'] if not r['warmup']))
    print('Dual seconds',statistics.median(r['processing_seconds'] for r in measured))
    for name,values in stages.items():
        print(name,'calls',len(values),'median ms',statistics.median(values)*1000,'total s',sum(values))


if __name__ == '__main__': main()
