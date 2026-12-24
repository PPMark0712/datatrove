"""Count tokens per document, keeping JSONL records and per-rank counts aligned."""

import json
import os
from itertools import islice
from pathlib import Path

from datatrove.data import Document
from datatrove.executor import LocalPipelineExecutor
from datatrove.io import get_datafolder
from datatrove.pipeline.tokens import TokensCounter
from datatrove.utils.common_argparser import get_common_argparser
from datatrove.utils.ranked_jsonl import check_output_path


def get_args(argv=None):
    parser = get_common_argparser()
    parser.add_argument("--tokenizer_path", required=True, help="Local tokenizer.json for counting tokens")
    args = parser.parse_args(argv)
    if not Path(args.tokenizer_path).is_file():
        parser.error("--tokenizer_path must be a local tokenizer.json file.")
    if args.tasks < 1 or args.workers < 1:
        parser.error("--tasks and --workers must be positive.")
    return args


def documents(source, filename):
    # Preserve the exact document schema, including top-level scores and duplicate IDs.
    for index, line in enumerate(source, start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        # JsonlReader skips empty documents. Never emit an unmatched count for them.
        if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError(f"Expected non-empty text in {filename}, row {index}")
        if not isinstance(row.setdefault("metadata", {}), dict):
            raise ValueError(f"Invalid metadata in {filename}, row {index}")
        yield Document(text=row["text"], id=str(index), metadata={"row": row})


class AnnotatedTokensCounter(TokensCounter):
    """Write one JSONL file per input and one count array per executor rank."""

    def __init__(self, args):
        super().__init__(args.tokenizer_path, batch_size=128)
        self.source = get_datafolder(args.input_path)
        self.annotated = get_datafolder(os.path.join(args.output_path, "annotated"))
        self.counts = get_datafolder(os.path.join(args.output_path, "token_count"))
        self.limit = args.limit
        self.files = self.source.list_files(glob_pattern=args.glob_pattern or "**/*.jsonl")
        if not self.files:
            raise ValueError("No input JSONL files found.")
        check_output_path(self.annotated.path, self.source.path)
        expected = {f"{rank:05d}.json" for rank in range(args.tasks)}
        if set(self.annotated.list_files()) - set(self.files) or set(self.counts.list_files()) - expected:
            raise ValueError("Output contains shards outside this run. Choose a new output directory.")

    def run(self, data=None, rank=0, world_size=1):
        counts = []
        for filename in self.files[rank::world_size]:
            with (
                self.source.open(filename, "rt", encoding="utf-8", compression="infer") as source,
                self.annotated.open(filename, "wt", encoding="utf-8", compression="infer") as dest,
            ):
                rows = documents(source, filename)
                if self.limit >= 0:
                    rows = islice(rows, self.limit - len(counts))
                for doc in super().run(rows, rank, world_size):
                    row = doc.metadata["row"]
                    count = doc.metadata["token_count"]
                    row["metadata"]["token_count"] = count
                    if "token_count" in row:
                        row["token_count"] = count
                    dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts.append(count)
        with self.counts.open(f"{rank:05d}.json", "w") as dest:
            json.dump(counts, dest)


def main():
    args = get_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    LocalPipelineExecutor(
        pipeline=[AnnotatedTokensCounter(args)],
        tasks=args.tasks,
        workers=min(args.tasks, args.workers),
        skip_completed=not args.rerun,
        logging_dir=os.path.join(args.output_path, "logs", "count_tokens"),
    ).run()


if __name__ == "__main__":
    main()
