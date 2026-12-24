"""Common CLI for the four standalone sampling scripts."""

import os
from pathlib import Path

from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.readers import JsonlReader
from datatrove.pipeline.samplers.selection import ApplySelection, SamplingIndex, SamplingRows
from datatrove.utils.common_argparser import get_common_argparser
from datatrove.utils.io_adapters import input_adapter
from datatrove.utils.ranked_jsonl import RankedJsonlWriter, check_output_path, check_output_shards


def get_args(method):
    parser = get_common_argparser()
    parser.add_argument("--sample_rate", type=float, required=True)
    parser.add_argument("--unit", choices=["doc", "token"], default="doc")
    parser.add_argument(
        "--score_source", choices=["none", "fcd", "cdf_gc"], default="none" if method == "random" else "fcd"
    )
    parser.add_argument("--score_path", help="Rank-aligned score directory. Otherwise read scores from metadata.")
    parser.add_argument(
        "--token_path", "--token_count_path", "--token_count_folder",
        help="Rank-aligned counts. Otherwise use token_count.",
    )
    parser.add_argument("--direction", choices=["high", "low"], default="high")
    parser.add_argument("--lower_is_better", dest="direction", action="store_const", const="low")
    parser.add_argument("--hard_ratio", type=float, default=0.5, help="Share of the Hard + CDF budget reserved for Hard.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hard_sample_ratio", type=float, help="Legacy option for the combined CDF sampler.")
    args = parser.parse_args()
    args.method = method
    if args.hard_sample_ratio is not None:
        args.hard_ratio = args.hard_sample_ratio
        if method == "cdf":
            args.method = "hard_cdf"
    if not 0 < args.sample_rate <= 1 or not 0 <= args.hard_ratio <= 1:
        parser.error("Expected 0 < sample_rate <= 1 and 0 <= hard_ratio <= 1")
    if method != "random" and args.score_source == "none":
        parser.error("This method requires a score source")
    if args.tasks < 1 or args.workers < 1 or not 0 <= args.seed <= 2**32 - 1:
        parser.error("Expected positive tasks and workers and a seed between 0 and 4294967295")
    # Each pass lists the input directory. Prevent the second pass from seeing
    # temporary indices or result files created by the first.
    if "://" not in args.input_path and Path(args.output_path).resolve().is_relative_to(Path(args.input_path).resolve()):
        parser.error("--output_path must be outside --input_path")
    return args


def run_sampling(method):
    args = get_args(method)
    folder = os.path.join(args.output_path, "index")
    logs = os.path.join(args.output_path, "logs")
    result = os.path.join(args.output_path, "result")
    check_output_path(result, args.input_path, *(p for p in (args.score_path, args.token_path) if p))
    check_output_shards(args.tasks, result)
    rows = SamplingRows(args.score_source, args.unit, args.score_path, args.token_path)
    rows.check_ranks(args.tasks)

    def run(log_path, *steps):
        reader = JsonlReader(
            data_folder=args.input_path, glob_pattern=args.glob_pattern, adapter=input_adapter, limit=args.limit
        )
        executor = LocalPipelineExecutor(
            pipeline=[reader, *steps],
            tasks=args.tasks,
            workers=min(args.workers, args.tasks),
            skip_completed=False,
            logging_dir=log_path,
        )
        executor.run()

    index = SamplingIndex(rows, folder)
    run(os.path.join(logs, "counter"), index)
    index.plan(
        args.tasks,
        method=args.method,
        sample_rate=args.sample_rate,
        direction=args.direction,
        hard_ratio=args.hard_ratio,
        seed=args.seed,
    )
    run(logs, ApplySelection(rows, folder), RankedJsonlWriter(result))
