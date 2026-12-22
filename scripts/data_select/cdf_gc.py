import os

from datatrove.executor import LocalPipelineExecutor
from datatrove.io import get_datafolder
from datatrove.pipeline.cdf_gc import (
    DocumentDependencyParser,
    DocumentPartOfSpeechPredictor,
    GcAnnotator,
    GcCombiner,
    GcNormalizer,
    LexicalDiversityCalculator,
    ProbabilityCalculator,
    ProbabilitySampler,
    SyntacticComplexityCalculator,
)
from datatrove.pipeline.readers import JsonlReader
from datatrove.pipeline.writers.jsonl import JsonlWriter
from datatrove.utils.common_argparser import get_common_argparser
from datatrove.utils.io_adapters import input_adapter, output_adapter


def get_args():
    parser = get_common_argparser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score-only", action="store_true", help="Write all scored documents without sampling")
    mode.add_argument("--sample-only", action="store_true", help="Sample a previous run's annotated shards on CPU")
    parser.add_argument("--score_path", help="Directory of normalized GC shards for --sample-only")
    parser.add_argument("--language", default="zh", choices=["zh"])
    parser.add_argument("--tokenizer_path", help="Path to tokenizer.json for counting tokens")
    parser.add_argument("--ltp_model_path", help="Path to Hugging Face model LTP/small")
    parser.add_argument("--workers_per_gpu", type=int, default=1)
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
    if not args.tokenizer_path:
        parser.error("Scoring requires --tokenizer_path.")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    args.n_gpus = len(devices.split(",")) if devices.strip() else 0
    if args.n_gpus == 0:
        parser.error("CDF-GC scoring requires CUDA_VISIBLE_DEVICES for dependency parsing.")
    return args


class RankedJsonlWriter(JsonlWriter):
    """Keep empty shards aligned, including when resampling yields no rows."""

    def __init__(self, output_folder):
        super().__init__(output_folder, adapter=output_adapter, compression=None)

    def run(self, data, rank=0, world_size=1):
        self.output_mg.get_file(f"{rank:05d}.jsonl")
        yield from super().run(data, rank, world_size)


def run_stage(args, name, pipeline, *, tasks=None, workers=None):
    tasks = tasks or args.tasks
    LocalPipelineExecutor(
        pipeline=pipeline,
        tasks=tasks,
        workers=min(tasks, workers or args.workers),
        # Recompute the probabilities and sample when the requested budget changes.
        skip_completed=not args.rerun and not args.sample_only,
        logging_dir=os.path.join(args.output_path, "logs", name),
    ).run()


def reader(args):
    return JsonlReader(
        data_folder=args.input_path,
        glob_pattern=args.glob_pattern,
        adapter=input_adapter,
        limit=args.limit,
    )


def check_output_path(output, *sources):
    # The writer opens each rank before consuming the reader, including empty ranks.
    if os.path.exists(output) and any(os.path.exists(path) and os.path.samefile(output, path) for path in sources):
        raise ValueError("The output directory must be separate from the documents and scores.")


def check_output_shards(tasks, *folders):
    expected = {f"{rank:05d}.jsonl" for rank in range(tasks)}
    for folder in folders:
        existing = get_datafolder(folder).list_files(glob_pattern="**/*.jsonl")
        if not expected.issuperset(existing):
            raise ValueError(f"{folder} contains shards outside this run. Choose a new output directory.")


def score_documents(args, gc_path, normalized_gc_path, annotated_path):
    from datatrove.pipeline.tokens import TokensCounter

    dependency_path = os.path.join(gc_path, "1_dependency_parsing")
    pos_path = os.path.join(gc_path, "2_part_of_speech_predicting")
    lexical_path = os.path.join(gc_path, "3_lexical_diversity")
    syntactic_path = os.path.join(gc_path, "4_syntactic_complexity")
    combined_path = os.path.join(gc_path, "5_combined_gc")
    # Normalization scans all combined shards, including any left over from a larger run.
    check_output_shards(args.tasks, combined_path, normalized_gc_path, annotated_path)
    run_stage(
        args, "gc/dependency_parsing",
        [
            reader(args),
            DocumentDependencyParser(
                language=args.language,
                output_folder=dependency_path,
                n_gpus=args.n_gpus,
                workers_per_gpu=args.workers_per_gpu,
                ltp_model_path=args.ltp_model_path,
            ),
        ],
        workers=args.n_gpus * args.workers_per_gpu,
    )
    run_stage(
        args, "gc/part_of_speech_predicting",
        [
            reader(args),
            TokensCounter(args.tokenizer_path),
            DocumentPartOfSpeechPredictor(language=args.language, output_folder=pos_path),
        ],
    )
    run_stage(
        args, "gc/gc_calculator",
        [
            LexicalDiversityCalculator(input_folder=pos_path, output_folder=lexical_path),
            SyntacticComplexityCalculator(input_folder=dependency_path, output_folder=syntactic_path),
            GcCombiner(
                lexical_diversity_folder=lexical_path,
                syntactic_complexity_folder=syntactic_path,
                output_folder=combined_path,
            ),
        ],
    )
    run_stage(
        args, "gc/normalize",
        [GcNormalizer(input_folder=combined_path, output_folder=normalized_gc_path)],
        tasks=1,
    )
    run_stage(
        args, "gc/annotate",
        [
            reader(args),
            GcAnnotator(gc_folder=normalized_gc_path),
            RankedJsonlWriter(annotated_path),
        ],
    )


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
        check_output_path(annotated_path, args.input_path)
        score_documents(args, gc_path, normalized_gc_path, annotated_path)
    if not args.score_only:
        sample_documents(args, annotated_path, normalized_gc_path)


if __name__ == "__main__":
    main()
