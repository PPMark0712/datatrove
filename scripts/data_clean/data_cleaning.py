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


def get_args(argv=None, stage=None):
    parser = get_common_argparser()
    parser.set_defaults(language_filter=False, quality_filter=False, minhash=False, pii=False,
                        tokenizer_path=None, input_layout="raw")

    def disable(name, help_text):
        parser.add_argument(f"--no-{name}", dest=name.replace("-", "_"), action="store_false", help=help_text)

    if stage is None:
        parser.add_argument("--tokenizer_path", help="Legacy token counting in the final writer")
        disable("language-filter", "Skip both language checks and fastText identification")
        disable("quality-filter", "Skip all Gopher and FineWeb checks")
        disable("pii", "Keep original email addresses and IP addresses")
    if stage in (None, "language"):
        parser.set_defaults(language_filter=True)
        parser.add_argument("--languages", nargs="+", default=["zh"])
        disable("language-match", "Accept all predicted languages")
        disable("language-score", "Skip the minimum language confidence of 0.65")
    if stage in (None, "quality"):
        parser.set_defaults(quality_filter=True)
        disable("gopher-repetition", "Skip within-document repetition checks")
        disable("gopher-quality", "Skip Gopher word and formatting checks")
        disable("fineweb-quality", "Skip FineWeb line quality checks")
    if stage in (None, "minhash"):
        parser.set_defaults(minhash=True)
        disable("minhash", "Skip near-duplicate document removal")
        if stage == "minhash":
            parser.add_argument("--pii", action="store_true", help="Also redact email addresses and IP addresses")
        else:
            parser.set_defaults(pii=True)
    if stage in ("quality", "minhash"):
        parser.add_argument(
            "--input_layout", choices=["raw", "language", "quality"] if stage == "minhash" else ["raw", "language"],
            help="raw: source JSONL, language: 1_language_filter/output, quality: 2_quality_filter",
        )
    args = parser.parse_args(argv)
    if args.tasks <= 0 or args.workers <= 0:
        parser.error("--tasks and --workers must be positive.")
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


def partition_inputs(args, stage=None):
    if args.input_layout != "raw":
        yield from read_groups(Path(args.input_path), args.input_layout)
        return

    reader = JsonlReader(args.input_path, glob_pattern=args.glob_pattern, adapter=input_adapter, limit=args.limit)
    if stage not in ("language", "quality") and not (args.language_filter or args.quality_filter or args.minhash):
        # Formatting alone needs neither a classifier nor a tokenizer partition.
        yield "all", reader
        return

    # A standalone command must still emit its advertised output when all
    # its checks are disabled. Assign tokenizer groups without invoking LID.
    partition = "1_language_filter" if args.language_filter or stage == "language" else "tokenizer_groups"
    folder = Path(args.output_path) / partition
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
    run_stage(args, partition, pipeline)
    yield from read_groups(folder / "output", "language")


def read_groups(root, layout):
    """Read only retained records, without walking the exclusions of a previous stage."""
    for group in sorted(root.glob("*")):
        partition = group / "output" if layout == "quality" else group
        if partition.is_dir() and any(partition.glob("*.jsonl")):
            yield group.name, JsonlReader(str(partition), adapter=input_adapter, glob_pattern="*.jsonl")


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


def filter_quality(args, inputs):
    for language, reader in inputs:
        tokenizer = language if language in ("en", "zh") else WhitespaceTokenizer()
        stage = join("2_quality_filter", language)
        folder = join(args.output_path, stage)
        output = join(folder, "output")
        filters = quality_filters(args, language, tokenizer, folder)
        run_stage(args, stage, [reader, *filters, JsonlWriter(output, compression=None)])


def filter_duplicates(args, inputs):
    for language, reader in inputs:
        # Keep a stable final output path even when near-duplicate removal is off.
        stage = join("3_minhash_deduplication", language)
        pipeline = [reader]
        if args.tokenizer_path:
            from datatrove.pipeline.tokens import TokensCounter

            pipeline.append(TokensCounter(args.tokenizer_path))
        if args.minhash:
            tokenizer = language if language in ("en", "zh") else WhitespaceTokenizer()
            pipeline.append(prepare_minhash(args, stage, reader, tokenizer))
        if args.pii:
            pipeline.append(PIIFormatter())
        pipeline.append(JsonlWriter(join(args.output_path, stage, "4_result", "output"), compression=None))
        run_stage(args, join(stage, "4_filter"), pipeline)


def main(argv=None, stage=None):
    args = get_args(argv, stage)
    groups = list(partition_inputs(args, stage))
    if stage == "language":
        return
    if args.quality_filter or stage == "quality":
        filter_quality(args, groups)
        groups = read_groups(Path(args.output_path) / "2_quality_filter", "quality")
    if stage != "quality":
        filter_duplicates(args, groups)


if __name__ == "__main__":
    main()
