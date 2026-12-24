"""Shared stages for standalone GC scoring and the combined CDF-GC workflow."""

import os

from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.cdf_gc import (
    DocumentDependencyParser,
    DocumentPartOfSpeechPredictor,
    GcAnnotator,
    GcCombiner,
    GcNormalizer,
    LexicalDiversityCalculator,
    SyntacticComplexityCalculator,
)
from datatrove.pipeline.readers import JsonlReader
from datatrove.utils.io_adapters import input_adapter
from datatrove.utils.ranked_jsonl import RankedJsonlWriter, check_output_path, check_output_shards


def add_scoring_args(parser):
    parser.add_argument("--language", default="zh", choices=["zh"])
    parser.add_argument("--tokenizer_path", help="Path to tokenizer.json for counting tokens")
    parser.add_argument("--reuse_tokens", action="store_true", help="Reuse a token_count on every input document")
    parser.add_argument("--ltp_model_path", help="Path to Hugging Face model LTP/small")
    parser.add_argument("--workers_per_gpu", type=int, default=1)
    parser.add_argument("--gpu_count", type=int, help="Use the first N visible GPUs for dependency parsing")


def validate_scoring_args(parser, args):
    if not args.reuse_tokens and not args.tokenizer_path:
        parser.error("Scoring requires --tokenizer_path or --reuse_tokens.")
    if args.tasks < 1 or args.workers < 1 or args.workers_per_gpu < 1:
        parser.error("--tasks, --workers and --workers_per_gpu must be positive.")
    devices = [device.strip() for device in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
    # A repeated ordinal does not make a second device available. CUDA also accepts GPU UUIDs.
    unique = {int(device) if device.isdecimal() else device for device in devices}
    if len(unique) != len(devices) or any(
        not device.isdecimal() and not device.startswith(("GPU-", "MIG-")) for device in devices
    ):
        parser.error("GC scoring requires a list of distinct GPUs in CUDA_VISIBLE_DEVICES.")
    args.n_gpus = args.gpu_count if args.gpu_count is not None else len(devices)
    if not 1 <= args.n_gpus <= len(devices):
        parser.error(f"--gpu_count must be between 1 and {len(devices)} (CUDA_VISIBLE_DEVICES).")


def counted_input(self, data, path, id_in_file):
    record = input_adapter(self, data, path, id_in_file)
    count = record["metadata"].get("token_count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError(f"Missing or invalid token_count in {path}, row {id_in_file + 1}")
    return record


def run_stage(args, name, pipeline, *, tasks=None, workers=None):
    tasks = tasks or args.tasks
    LocalPipelineExecutor(
        pipeline=pipeline,
        tasks=tasks,
        workers=min(tasks, args.workers, workers or args.workers),
        # Recompute the probabilities and sample when the requested budget changes.
        skip_completed=not args.rerun and not getattr(args, "sample_only", False),
        logging_dir=os.path.join(args.output_path, "logs", name),
    ).run()


def reader(args):
    return JsonlReader(
        data_folder=args.input_path,
        glob_pattern=args.glob_pattern,
        adapter=counted_input if args.reuse_tokens else input_adapter,
        limit=args.limit,
    )


def score_documents(args, gc_path, normalized_gc_path, annotated_path):
    check_output_path(annotated_path, args.input_path)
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
    pos_pipeline = [reader(args)]
    if not args.reuse_tokens:
        from datatrove.pipeline.tokens import TokensCounter

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        pos_pipeline.append(TokensCounter(args.tokenizer_path, batch_size=128))
    pos_pipeline.append(DocumentPartOfSpeechPredictor(language=args.language, output_folder=pos_path))
    run_stage(args, "gc/part_of_speech_predicting", pos_pipeline)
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
