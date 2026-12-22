"""Run the selected cleaning rules, retaining per-stage exclusions and resumable logs."""

import re
from os.path import join
from pathlib import Path

from datatrove.data import Document
from datatrove.executor.local import LocalPipelineExecutor
from datatrove.pipeline.dedup.minhash import (
    MinhashConfig,
    MinhashDedupBuckets,
    MinhashDedupCluster,
    MinhashDedupFilter,
    MinhashDedupSignature,
)
from datatrove.pipeline.filters import FineWebQualityFilter, GopherQualityFilter, GopherRepetitionFilter, LanguageFilter
from datatrove.pipeline.formatters import PIIFormatter
from datatrove.pipeline.readers import JsonlReader
from datatrove.pipeline.tokens import TokensCounter
from datatrove.pipeline.writers.jsonl import JsonlWriter
from datatrove.utils.common_argparser import get_common_argparser
from datatrove.utils.hashing import HashConfig
from datatrove.utils.io_adapters import input_adapter, output_adapter
from datatrove.utils.word_tokenizers import WhitespaceTokenizer


def duplicate_output_adapter(self, document: Document) -> dict:
    data = output_adapter(self, document)
    data.setdefault("metadata", {})["filter_reason"] = "minhash_duplicate"
    return data


class AuditedLanguageFilter(LanguageFilter):
    def filter(self, doc):
        # The base filter also tests *secondary* predictions. Apply both rules to
        # the single best prediction that determines the document's output folder.
        super().filter(doc)
        if self.languages is not None and doc.metadata["language"] not in self.languages:
            return False, "other_language"
        if doc.metadata["language_score"] < self.language_threshold:
            return False, "low_language_score"
        return True


class LanguageExclusionWriter(JsonlWriter):
    def write(self, document, rank=0):
        # Keep the established audit paths while storing the precise reason in metadata.
        low_score = document.metadata["filter_reason"] == "low_language_score"
        folder = "2_below_language_score_threshold" if low_score else "1_other_languages"
        super().write(document, rank, folder=folder)


class UnfilteredWriter(JsonlWriter):
    """Choose a tokenizer for downstream filters without running or emulating language ID."""

    def write(self, document, rank=0):
        language = document.metadata.get("language")
        if language not in ("zh", "en"):
            language = "zh" if re.search(r"[\u3400-\u9fff]", document.text) else "und"
        # Do not overwrite an existing language label or use arbitrary metadata as a path.
        super().write(document, rank, language=language)


def get_args(argv=None):
    parser = get_common_argparser()
    parser.add_argument("--languages", nargs="+", default=["zh"])
    parser.add_argument("--tokenizer_path", type=str, default=None)
    for name, help_text in (
        ("language-filter", "Skip both language checks and fastText identification"),
        ("language-match", "Accept all predicted languages"),
        ("language-score", "Skip the minimum language confidence of 0.65"),
        ("quality-filter", "Skip all Gopher and FineWeb checks"),
        ("gopher-repetition", "Skip within-document repetition checks"),
        ("gopher-quality", "Skip Gopher word and formatting checks"),
        ("fineweb-quality", "Skip FineWeb line quality checks"),
        ("minhash", "Skip near-duplicate document removal"),
        ("pii", "Keep original email addresses and IP addresses"),
    ):
        parser.add_argument(f"--no-{name}", dest=name.replace("-", "_"), action="store_false", help=help_text)
    args = parser.parse_args(argv)
    args.language_filter = args.language_filter and (args.language_match or args.language_score)
    args.quality_filter = args.quality_filter and (args.gopher_repetition or args.gopher_quality or args.fineweb_quality)
    return args


def run_stage(args, stage, pipeline, tasks=None):
    tasks = args.tasks if tasks is None else tasks
    LocalPipelineExecutor(
        pipeline=pipeline,
        tasks=tasks,
        workers=min(tasks, args.workers),
        logging_dir=join(args.output_path, "logs", stage),
        skip_completed=not args.rerun,
    ).run()


def partition_inputs(args):
    reader = JsonlReader(args.input_path, glob_pattern=args.glob_pattern, adapter=input_adapter, limit=args.limit)
    if not (args.language_filter or args.quality_filter or args.minhash):
        # Formatting alone needs neither a classifier nor a tokenizer partition.
        yield "all", reader
        return

    stage = "1_language_filter" if args.language_filter else "tokenizer_groups"
    folder = Path(args.output_path) / stage
    pipeline = [reader]
    if args.language_filter:
        pipeline.append(
            AuditedLanguageFilter(
                languages=args.languages if args.language_match else None,
                language_threshold=0.65 if args.language_score else 0,
                label_only=True,
                exclusion_writer=LanguageExclusionWriter(
                    str(folder / "removed"), output_filename="${folder}/${rank}.jsonl", compression=None
                ),
            )
        )
    writer = JsonlWriter if args.language_filter else UnfilteredWriter
    pipeline.append(writer(str(folder / "output"), output_filename="${language}/${rank}.jsonl", compression=None))
    run_stage(args, stage, pipeline)
    for partition in sorted((folder / "output").glob("*")):
        if partition.is_dir() and any(partition.glob("*.jsonl")):
            yield partition.name, JsonlReader(str(partition), adapter=input_adapter)


def gopher_quality_options(language: str) -> dict:
    """Use language-specific stop words only where the workbench has a matching list."""
    if language == "zh":
        return {
            "min_avg_word_length": 1,
            "stop_words": ["的", "了", "在", "是", "和", "有", "也", "与", "对"],
        }
    if language != "en":
        return {"min_stop_words": None}
    return {}


def quality_filters(args, language, tokenizer, folder):
    def exclusions(rule):
        return JsonlWriter(
            join(folder, "removed", rule), output_filename="${filter_reason}/${rank}.jsonl", compression=None
        )

    if args.gopher_repetition:
        yield GopherRepetitionFilter(
            language=tokenizer,
            dup_n_grams=((5, 0.25), (6, 0.23), (7, 0.20), (8, 0.19), (9, 0.18), (10, 0.17)),
            exclusion_writer=exclusions("1_gopher_repetition_filter"),
        )
    if args.gopher_quality:
        yield GopherQualityFilter(
            language=tokenizer,
            **gopher_quality_options(language),
            exclusion_writer=exclusions("2_gopher_quality_filter"),
        )
    if args.fineweb_quality:
        yield FineWebQualityFilter(language=tokenizer, exclusion_writer=exclusions("4_fineweb_quality_filter"))


def prepare_minhash(args, stage, reader, tokenizer):
    folder = join(args.output_path, stage)
    signatures = join(folder, "1_signatures")
    buckets = join(folder, "2_buckets")
    remove_ids = join(folder, "3_remove_ids")
    config = MinhashConfig(
        hash_config=HashConfig(hash_fc="sha1", precision=64),
        num_buckets=14,
        hashes_per_bucket=8,
        n_grams=5,
    )
    run_stage(
        args,
        join(stage, "1_signatures"),
        [reader, MinhashDedupSignature(language=tokenizer, output_folder=signatures, config=config)],
    )
    run_stage(
        args,
        join(stage, "2_buckets"),
        [MinhashDedupBuckets(input_folder=signatures, output_folder=buckets, config=config)],
        tasks=config.num_buckets,
    )
    run_stage(
        args,
        join(stage, "3_cluster"),
        [MinhashDedupCluster(input_folder=buckets, output_folder=remove_ids, config=config)],
        tasks=1,
    )
    return MinhashDedupFilter(
        input_folder=remove_ids,
        exclusion_writer=JsonlWriter(
            join(folder, "4_result", "removed"), adapter=duplicate_output_adapter, compression=None
        ),
    )


def main(argv=None):
    args = get_args(argv)
    for language, reader in partition_inputs(args):
        tokenizer = language if language in ("en", "zh") else WhitespaceTokenizer()
        if args.quality_filter:
            stage = join("2_quality_filter", language)
            folder = join(args.output_path, stage)
            output = join(folder, "output")
            filters = quality_filters(args, language, tokenizer, folder)
            run_stage(args, stage, [reader, *filters, JsonlWriter(output, compression=None)])
            if not any(Path(output).glob("*.jsonl")):
                continue
            reader = JsonlReader(output, adapter=input_adapter)

        # Keep a stable final output path even when near-duplicate removal is off.
        stage = join("3_minhash_deduplication", language)
        pipeline = [reader]
        if args.tokenizer_path:
            pipeline.append(TokensCounter(args.tokenizer_path))
        if args.minhash:
            pipeline.append(prepare_minhash(args, stage, reader, tokenizer))
        if args.pii:
            pipeline.append(PIIFormatter())
        pipeline.append(JsonlWriter(join(args.output_path, stage, "4_result", "output"), compression=None))
        run_stage(args, join(stage, "4_filter"), pipeline)


if __name__ == "__main__":
    main()
