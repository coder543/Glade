"""Compare phone alignment outputs with the Mac's identical supplied inputs."""


def expected_graph_calls(metadata, run):
    """Derive call counts from actual outputs, including each cached prefill block."""
    from collections import Counter
    from math import ceil
    counts = Counter()
    stages = len(metadata['text_stage_boundaries']) - 1
    for segment in run['segments']:
        result = segment['result']
        positions = result['audioPositions']
        counts['subsampling'] += ceil(positions / (metadata['cnn_positions_per_chunk'] * metadata['cnn_batch']))
        counts['audio'] += ceil(positions / metadata['audio_window_positions'])
        counts['head'] += ceil(len(result['timestampClasses']) / metadata['head_capacity'])
        dense = result['textCapacity'] in metadata['text_capacities']
        blocks = 1 if dense else ceil(len(result['inputTokenIDs']) / metadata['text_prefill_capacity'])
        for stage in range(stages):
            counts[('text_' if dense else 'prefill_') + str(stage)] += blocks
    return dict(counts)


def compare(source, target):
    def segments(run):
        return run.get('segments') or [dict(start_sample=0, sample_count=round(source['audio_seconds']*16000), result=run['result'])]

    reference = segments(source['runs'][-1])
    expected = [value for segment in reference for value in segment['result']['timestampClasses']]
    results = []
    for index, run in enumerate(target['runs']):
        actual_segments = segments(run)
        actual = [value for segment in actual_segments for value in segment['result']['timestampClasses']]
        def inputs(rows):
            return [(s['start_sample'], s['sample_count'], s['result']['inputTokenIDs']) for s in rows]
        same_count = len(actual) == len(expected)
        difference = [abs(a-b) for a, b in zip(actual, expected)] if same_count else []
        results.append(dict(run=index+1, input_plan_matches=inputs(actual_segments) == inputs(reference),
            timestamp_count_matches=same_count, timestamp_classes=len(actual),
            exact_timestamp_classes=sum(d == 0 for d in difference),
            maximum_class_difference=max(difference, default=None),
            repaired_words_match=[s['result']['words'] for s in actual_segments] == [s['result']['words'] for s in reference]))
    return dict(runs=results, scope='Raw timestamp classes and repaired word times; class width is 80 ms. This checks port agreement, not independent human timing accuracy.')
