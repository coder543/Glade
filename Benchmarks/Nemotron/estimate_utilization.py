"""Useful, unpadded arithmetic divided by measured time; not hardware occupancy.

Counts two FLOPs per multiply-add. Excludes CPU frontend/RNNT work, alignment
padding, normalization, activations, softmax and data movement. Relative-position
projection of constants happens during authoring, not at runtime.
"""
import argparse
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--placement", type=Path, required=True)
    parser.add_argument("--peak-tflops", type=float, default=18.6,
                        help="Provisional M3 reference, not a measured ceiling on this Mac")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark.read_text())
    placement = json.loads(args.placement.read_text())
    assert benchmark["chunk_milliseconds"] == 1120 and not benchmark["paced"]
    runs = [r for r in benchmark["runs"] if not r["warmup"]]
    representative = sorted(runs, key=lambda r: r["processing_seconds"])[len(runs)//2]
    layers, width, ff, queries, keys = 24, 1024, 4096, 14, 84
    # Two FF modules; Q/K/V/O; GLU up + conv output; depthwise convolution.
    block_parameters = layers * (4*width*ff + 7*width**2 + 9*width)
    encoder = dict(
        blocks=2*queries*block_parameters,
        output_projection=2*queries*width*640,
        attention_qk_pv=4*layers*queries*keys*width,
        relative_position=2*layers*8*queries*(128*98 + 98*keys))
    subsampling = sum((
        2*256*65*56*9,           # stem
        2*256*33*28*9,           # first depthwise
        2*256*256*33*28,         # first pointwise
        2*256*17*14*9,           # second depthwise
        2*256*256*17*14,         # second pointwise
        2*queries*4352*1024))    # output projection
    # Scale steady-state useful work to real audio, excluding final padded tail.
    # Initial shorter history changes <0.01% of full-recording arithmetic.
    useful_updates = benchmark["audio_seconds"] / 1.12
    encoder_tf = sum(encoder.values()) * useful_updates / 1e12
    all_tf = encoder_tf + subsampling * useful_updates / 1e12
    encoder_seconds = sum(representative["stages"]["encoder"])
    ane_ms = placement["stages"]["Nemotron encoder"]["median_ane_ms"]

    def efficiency(flops, seconds):
        tflops = flops / seconds / 1e12
        return dict(seconds=seconds, useful_tflops_per_second=tflops,
                    percent_of_provisional_peak=100*tflops/args.peak_tflops)

    report = dict(
        audio_seconds=benchmark["audio_seconds"], provisional_peak_tflops=args.peak_tflops,
        block_matrix_parameters=block_parameters, encoder_flops_per_update=encoder,
        subsampling_flops_per_update=subsampling, useful_equivalent_updates=useful_updates,
        actual_encoder_updates=representative["encoder_updates"],
        useful_encoder_tflops=encoder_tf, useful_total_ane_tflops=all_tf,
        whole_pipeline=efficiency(all_tf*1e12, statistics.median(r["processing_seconds"] for r in runs)),
        encoder_calls=efficiency(encoder_tf*1e12, encoder_seconds),
        encoder_hardware_intervals=efficiency(sum(encoder.values()), ane_ms/1000),
        ideal_w8_weight_only_flops_per_byte=2*queries,
        weight_only_bandwidth_at_median_ane_gb_s=block_parameters/(ane_ms/1000)/1e9,
        notes=[
            "Only dominant graph arithmetic is counted; no physical alignment padding or CPU work.",
            "Steady-state work scaled to real audio excludes the final padded update; startup differences are negligible.",
            "Hardware duration comes from a separate short trace, not the full untraced recording.",
            "Weight traffic estimate assumes one W8 read per block weight per update; not measured bandwidth.",
            "Useful-FLOP efficiency is not ALU occupancy; the 18.6 TFLOP/s denominator is provisional."])
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
