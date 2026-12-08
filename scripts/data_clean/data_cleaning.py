import os
import dataclasses
from functools import partial

from datatrove.executor.local import LocalPipelineExecutor
from datatrove.pipeline.dedup import MinhashDedupCluster, MinhashDedupFilter, MinhashDedupSignature
from datatrove.pipeline.dedup.minhash import MinhashConfig, MinhashDedupBuckets
from datatrove.pipeline.filters import (
    C4QualityFilter,
    FineWebQualityFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    LanguageFilter,
    LambdaFilter
)
from datatrove.pipeline.formatters import PIIFormatter
from datatrove.pipeline.readers import JsonlReader
from datatrove.pipeline.tokens import TokensCounter
from datatrove.pipeline.writers.jsonl import JsonlWriter
from datatrove.utils.hashing import HashConfig
from datatrove.utils.common_argparser import get_common_argparser
from datatrove.data import Document


def raw_input_adapter(self, data: dict, path: str, id_in_file: int | str):
    # Adapts raw input data to the internal initial format
    return {
        "text": data.pop("text", ""),
        "id": data.pop("id", f"{path}/{id_in_file}"),
        "metadata": {
            **data.pop("metadata", {}),
            **data
        },
    }


def output_adapter(self, document: Document) -> dict:
    # Converts internal Document object to a unified output format
    data = {key: val for key, val in dataclasses.asdict(document).items() if val}
    return data


def duplicate_output_adapter(self, document: Document) -> dict:
    data = output_adapter(self, document)
    data.setdefault("metadata", {})["filter_reason"] = "minhash_duplicate"
    return data


class AuditedLanguageFilter(LanguageFilter):
    def filter(self, doc):
        keep = super().filter(doc)
        if keep:
            return True
        reason = "other_language" if doc.metadata["language"] not in self.languages else "low_language_score"
        return False, reason


def processed_input_adapter(self, data: dict, path: str, id_in_file: int | str):
    # Adapts processed output-format data back to the internal format
    return {
        "text": data.pop("text", ""),
        "id": data.pop("id", f"{path}/{id_in_file}"),
        "metadata": {
            **data.pop("metadata", {}),
            **data
        },
    }


def wudao_adapter(self, data: dict, path: str, id_in_file: int | str):
    return {
        "text": data.pop("title") + "\n" + data.pop("content"),
        "id": data.pop("id", f"{path}/{id_in_file}"),
        "media": data.pop("media", []),
        "metadata": data,
    }


def get_args():
    parser = get_common_argparser()
    parser.add_argument("--languages", nargs="+", default=["zh"])
    parser.add_argument("--tokenizer_path", type=str, default=None)
    args = parser.parse_args()
    return args


def gopher_quality_options(language: str) -> dict:
    """Keep quality checks enabled, with word rules adapted to Chinese."""
    if language == "zh":
        return {
            "min_avg_word_length": 1,
            "stop_words": ["的", "了", "在", "是", "和", "有", "也", "与", "对"],
        }
    return {}


def main():
    args = get_args()
    MAIN_OUTPUT_PATH = args.output_path
    LOG_PATH = os.path.join(MAIN_OUTPUT_PATH, "logs")
    LANGUAGE_FILTER_PATH = os.path.join(MAIN_OUTPUT_PATH, "1_language_filter")
    LANGUAGE_FILTER_REMOVE_PATH = os.path.join(LANGUAGE_FILTER_PATH, "removed")
    LANGUAGE_FILTER_OUTPUT_PATH = os.path.join(LANGUAGE_FILTER_PATH, "output")

    QUALITY_FILTERING_PATH = os.path.join(MAIN_OUTPUT_PATH, "2_quality_filter")

    MINHASH_PATH = os.path.join(MAIN_OUTPUT_PATH, "3_minhash_deduplication")
    
    """
    ==============================
    1. language filter
    ==============================
    """
    def above_language_threshold(doc, language_threshold=0.65):
        return doc.metadata["language_score"] >= language_threshold
    
    language_filter_executor = LocalPipelineExecutor(
        pipeline=[
            JsonlReader(
                args.input_path,
                glob_pattern=args.glob_pattern,
                adapter=raw_input_adapter,
                limit=args.limit,
            ),
            AuditedLanguageFilter(
                languages=args.languages,
                exclusion_writer=JsonlWriter(
                    os.path.join(LANGUAGE_FILTER_REMOVE_PATH, "1_other_languages"),
                    adapter=output_adapter,
                    compression=None
                )
            ),
            LambdaFilter(
                filter_function=partial(above_language_threshold, language_threshold=0.65),
                exclusion_writer=JsonlWriter(
                    os.path.join(LANGUAGE_FILTER_REMOVE_PATH, "2_below_language_score_threshold"),
                    adapter=output_adapter,
                    compression=None
                )
            ),
            JsonlWriter(
                LANGUAGE_FILTER_OUTPUT_PATH,
                output_filename="${language}/${rank}.jsonl",
                adapter=output_adapter,
                compression=None,
            )
        ],
        tasks=args.tasks,
        workers=args.workers,
        logging_dir=os.path.join(LOG_PATH, "1_language_filter"),
        skip_completed=not args.rerun
    )
    language_filter_executor.run()

    """
    ==============================
    2. quality filter
    ==============================
    """

    if not os.path.isdir(LANGUAGE_FILTER_OUTPUT_PATH):
        print("[SKIP] No documents survived language filtering.")
        return
    language_folders = sorted(os.listdir(LANGUAGE_FILTER_OUTPUT_PATH))
    for language in language_folders:
        QUALITY_FILTERING_REMOVE_PATH = os.path.join(QUALITY_FILTERING_PATH, language, "removed")
        QUALITY_FILTERING_OUTPUT_PATH = os.path.join(QUALITY_FILTERING_PATH, language, "output")
        quality_filter_executor = LocalPipelineExecutor(
            pipeline=[         
                JsonlReader(
                    os.path.join(LANGUAGE_FILTER_OUTPUT_PATH, language),
                    adapter=processed_input_adapter,
                ),
                GopherRepetitionFilter(
                    language=language,
                    # top_n_grams=((2, 0.083799), (3, 0.092784), (4, 0.106796)),
                    dup_n_grams=((5, 0.25), (6, 0.23), (7, 0.20), (8, 0.19), (9, 0.18), (10, 0.17)),
                    exclusion_writer=JsonlWriter(
                        os.path.join(QUALITY_FILTERING_REMOVE_PATH, "1_gopher_repetition_filter"),
                        output_filename="${filter_reason}/${rank}.jsonl",
                        adapter=output_adapter,
                        compression=None
                    )
                ),
                GopherQualityFilter(
                    language=language,
                    **gopher_quality_options(language),
                    exclusion_writer=JsonlWriter(
                        os.path.join(QUALITY_FILTERING_REMOVE_PATH, "2_gopher_quality_filter"),
                        output_filename="${filter_reason}/${rank}.jsonl",
                        adapter=output_adapter,
                        compression=None
                    )
                ),
                FineWebQualityFilter(
                    language=language,
                    exclusion_writer=JsonlWriter(
                        os.path.join(QUALITY_FILTERING_REMOVE_PATH, "4_fineweb_quality_filter"),
                        output_filename="${filter_reason}/${rank}.jsonl",
                        adapter=output_adapter,
                        compression=None
                    )
                ),
                JsonlWriter(
                    QUALITY_FILTERING_OUTPUT_PATH,
                    adapter=output_adapter,
                    compression=None
                )
            ],
            tasks=args.tasks,
            workers=args.workers,
            logging_dir=os.path.join(LOG_PATH, "2_quality_filter", language),
            skip_completed=not args.rerun
        )
        quality_filter_executor.run()

        if not os.path.isdir(QUALITY_FILTERING_OUTPUT_PATH) or not os.listdir(QUALITY_FILTERING_OUTPUT_PATH):
            print(f"[SKIP] No documents survived quality filtering for language '{language}', skipping minhash dedup.")
            continue
    
        """
        ==============================
        3. minhash deduplication
        ==============================
        Note: High memory usage; potential bugs.
        """
        MINHASH_SIGNATURE_PATH = os.path.join(MINHASH_PATH, language, "1_signatures")
        MINHASH_BUCKETS_PATH = os.path.join(MINHASH_PATH, language, "2_buckets")
        MINHASH_REMOVE_IDS_PATH = os.path.join(MINHASH_PATH, language, "3_remove_ids")
        MINHASH_RESULT_PATH = os.path.join(MINHASH_PATH, language, "4_result")

        minhash_config = MinhashConfig(
            hash_config=HashConfig(
                hash_fc="sha1",  # better precision -> fewer false positives (collisions)
                precision=64,
            ),
            num_buckets=14,
            hashes_per_bucket=8,
            n_grams=5,
        )

        MINHASH_INPUT_READER = JsonlReader(
            QUALITY_FILTERING_OUTPUT_PATH,
            adapter=processed_input_adapter,
        )

        minhash_signature_executor = LocalPipelineExecutor(
            pipeline=[
                MINHASH_INPUT_READER,
                MinhashDedupSignature(
                    language=language,
                    output_folder=MINHASH_SIGNATURE_PATH,
                    config=minhash_config
                ),
            ],
            tasks=args.tasks,
            workers=args.workers,
            logging_dir=os.path.join(LOG_PATH, "3_minhash_deduplication", language, "1_signatures"),
            skip_completed=not args.rerun
        )

        minhash_buckets_executor = LocalPipelineExecutor(
            pipeline=[
                MinhashDedupBuckets(
                    input_folder=MINHASH_SIGNATURE_PATH,
                    output_folder=MINHASH_BUCKETS_PATH,
                    config=minhash_config
                ),
            ],
            tasks=minhash_config.num_buckets,
            workers=args.workers,
            logging_dir=os.path.join(LOG_PATH, "3_minhash_deduplication", language, "2_buckets"),
            skip_completed=not args.rerun,
            depends=minhash_signature_executor,
        )

        minhash_cluster_executor = LocalPipelineExecutor(
            pipeline=[
                MinhashDedupCluster(
                    input_folder=MINHASH_BUCKETS_PATH,
                    output_folder=MINHASH_REMOVE_IDS_PATH,
                    config=minhash_config,
                ),
            ],
            tasks=1,
            logging_dir=os.path.join(LOG_PATH, "3_minhash_deduplication", language, "3_cluster"),
            skip_completed=not args.rerun,
            depends=minhash_buckets_executor,
        )

        minhash_filter_pipeline = [
                MINHASH_INPUT_READER,
        ]
        if args.tokenizer_path:
            minhash_filter_pipeline.append(TokensCounter(args.tokenizer_path))
        minhash_filter_pipeline.extend([
                MinhashDedupFilter(
                    input_folder=MINHASH_REMOVE_IDS_PATH,
                    exclusion_writer=JsonlWriter(
                        os.path.join(MINHASH_RESULT_PATH, "removed"),
                        adapter=duplicate_output_adapter,
                        compression=None
                    )
                ),
                PIIFormatter(),
                JsonlWriter(
                    os.path.join(MINHASH_RESULT_PATH, "output"),
                    adapter=output_adapter,
                    compression=None
                )
        ])

        minhash_filter_executor = LocalPipelineExecutor(
            pipeline=minhash_filter_pipeline,
            tasks=args.tasks,
            workers=args.workers,
            logging_dir=os.path.join(LOG_PATH, "3_minhash_deduplication", language, "4_filter"),
            skip_completed=not args.rerun,
            depends=minhash_cluster_executor,
        )
        minhash_filter_executor.run()


if __name__ == "__main__":
    main()
