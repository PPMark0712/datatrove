"""Keep rank-aligned JSONL outputs separate from their input and score files."""

import os

from datatrove.io import get_datafolder
from datatrove.pipeline.writers.jsonl import JsonlWriter
from datatrove.utils.io_adapters import output_adapter


class RankedJsonlWriter(JsonlWriter):
    """Keep empty shards aligned, including when resampling yields no rows."""

    def __init__(self, output_folder):
        super().__init__(output_folder, adapter=output_adapter, compression=None)

    def run(self, data, rank=0, world_size=1):
        self.output_mg.get_file(f"{rank:05d}.jsonl")
        yield from super().run(data, rank, world_size)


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
