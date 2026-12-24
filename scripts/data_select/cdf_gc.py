"""Compatibility CLI for the original combined scoring and token-budget sampling workflow."""

import os

from datatrove.io import get_datafolder
from datatrove.pipeline.cdf_gc import ProbabilityCalculator, ProbabilitySampler
from datatrove.pipeline.cdf_gc.scoring import add_scoring_args, run_stage, score_documents, validate_scoring_args
from datatrove.pipeline.readers import JsonlReader
from datatrove.utils.common_argparser import get_common_argparser
from datatrove.utils.io_adapters import input_adapter
from datatrove.utils.ranked_jsonl import RankedJsonlWriter, check_output_path, check_output_shards


def get_args():
    parser = get_common_argparser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score-only", action="store_true", help="Write all scored documents without sampling")
    mode.add_argument("--sample-only", action="store_true", help="Sample a previous run's annotated shards on CPU")
    parser.add_argument("--score_path", help="Directory of normalized GC shards for --sample-only")
    add_scoring_args(parser)
    parser.add_argument("--sample_rate", type=float)
    parser.add_argument("--rate_for_hard_sample", type=float, default=0.4)
    args = parser.parse_args()
    if not args.score_only and (args.sample_rate is None or not 0 < args.sample_rate <= 1):
        parser.error("Sampling requires --sample_rate in (0, 1].")
    if not 0 <= args.rate_for_hard_sample <= 1:
        parser.error("--rate_for_hard_sample must be in [0, 1].")
    if args.sample_only:
        if args.limit != -1:
            parser.error("--sample-only requires all rows of the annotated shards.")
        return args
    if args.score_path:
        parser.error("--score_path is only valid with --sample-only.")
    validate_scoring_args(parser, args)
    return args


def sample_documents(args, annotated_path, normalized_gc_path):
    pattern = (args.glob_pattern if args.sample_only else None) or "*.jsonl"
    sampling_path = os.path.join(args.output_path, "2_sampling")
    result_path = os.path.join(sampling_path, "2_sample_result")
    check_output_path(result_path, annotated_path, normalized_gc_path)
    scores = get_datafolder(normalized_gc_path).list_files(glob_pattern="*.jsonl")
    annotated = get_datafolder(annotated_path).list_files(glob_pattern=pattern)
    if not scores or scores != annotated or scores != [f"{rank:05d}.jsonl" for rank in range(len(scores))]:
        raise ValueError("Expected matching annotated and normalized GC shards numbered from 00000.jsonl")
    check_output_shards(len(scores), result_path)

    probability_path = os.path.join(sampling_path, "1_probability")
    run_stage(
        args, "sampling/probability_calculator",
        [
            ProbabilityCalculator(
                input_folder=normalized_gc_path,
                output_folder=probability_path,
                sample_token_rate=args.sample_rate,
                rate_for_hard_sample=args.rate_for_hard_sample,
            ),
        ],
        tasks=1,
    )
    run_stage(
        args, "sampling/sample_result",
        [
            JsonlReader(data_folder=annotated_path, glob_pattern=pattern, adapter=input_adapter),
            ProbabilitySampler(
                prob_folder=probability_path,
                gc_folder=normalized_gc_path,
                verify_scores=True,
            ),
            RankedJsonlWriter(result_path),
        ],
        # The rank mapping was fixed at scoring time, independent of the requested workers.
        tasks=len(scores),
    )


def main():
    args = get_args()
    gc_path = os.path.join(args.output_path, "1_gc_data")
    normalized_gc_path = args.score_path or os.path.join(gc_path, "6_normalized_gc")
    annotated_path = args.input_path if args.sample_only else os.path.join(args.output_path, "annotated")
    if not args.sample_only:
        score_documents(args, gc_path, normalized_gc_path, annotated_path)
    if not args.score_only:
        sample_documents(args, annotated_path, normalized_gc_path)


if __name__ == "__main__":
    main()
