"""Count dominant encoder/editor arithmetic from shapes; never hardware occupancy.

Includes graph padding and halo work, excludes normalization, nonlinearities,
copies and quantization overhead. Uses checkpoint tensor shapes without loading
the weights. A multiply plus add counts as two operations.
"""
import argparse
import json
import math
from pathlib import Path
import struct


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    with (args.checkpoint/'model.safetensors').open('rb') as f:
        header = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
    def size(name):
        return math.prod(header[name]['shape'])
    report = json.loads(args.report.read_text())
    metadata = json.loads((Path(report['model'])/'metadata.json').read_text())
    encoder = metadata['config']['encoder_config']
    d, heads, head, context, layers = [encoder[k] for k in ['hidden_dim', 'num_heads', 'dim_head', 'context_size', 'num_layers']]
    per_frame = 2 * (size('encoder.input_linear.weight') + size('encoder.out.weight') + size('encoder.out_mid.weight'))
    for layer in range(layers):
        prefix = f'encoder.layers.{layer}.'
        dense = sum(size(name) for name in header if name.startswith(prefix) and name.endswith('.weight')
                    and len(header[name]['shape']) >= 2 and '.rel_pos_emb.' not in name)
        per_frame += 2 * dense + 2 * heads * head * (2 * context - 1) + 4 * d * context
    text = metadata['config']['text_config']
    editor_d, middle, editor_layers = [text[k] for k in ['hidden_size', 'intermediate_size', 'num_hidden_layers']]
    ratio = text['num_key_value_heads'] / text['num_attention_heads']
    editor_parameters = editor_layers * ((2 + 2 * ratio) * editor_d ** 2 + 3 * editor_d * middle)
    width, halo = metadata['encoder_tile'], metadata['encoder_halo']
    results = []
    for run in report['runs']:
        frames = [(s['end_sample'] - s['start_sample']) // 320 for s in run['segments']]
        encoder_counts = run.get('encoder_shape_counts')
        tiled_frames = (sum(int(s) * count for s, count in encoder_counts.items()) if encoder_counts
                        else sum(math.ceil(n / (width - 2 * halo)) * width for n in frames))
        shape_counts = run.get('editor_shape_counts', {str(metadata['query_tile']): len(frames)})
        editor_flops = sum(count * (2 * int(s) * editor_parameters + 4 * editor_layers * int(s) ** 2 * editor_d)
                           for s, count in shape_counts.items())
        results.append(dict(seconds=run['seconds'], valid_encoder_frames=sum(frames), exported_encoder_frames=tiled_frames,
                            encoder_padding_and_halo_ratio=tiled_frames / sum(frames), encoder_dense_flops=tiled_frames * per_frame,
                            editor_dense_flops=editor_flops, editor_shape_counts=shape_counts,
                            encoder_shape_counts=encoder_counts))
    result = dict(report=str(args.report), encoder_dense_flops_per_frame=per_frame, runs=results,
                  scope='Dominant graph arithmetic only, including padding and repeated halos. Not actual executed hardware instructions, ALU occupancy, a memory-bandwidth measurement, or complete-model FLOPs. Encoder relative-position projection and score/value products included; projector and vocabulary heads omitted.')
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
