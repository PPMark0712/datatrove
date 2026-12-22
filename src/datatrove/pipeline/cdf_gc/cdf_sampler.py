import json
import random

from datatrove.data import DocumentsPipeline
from datatrove.io import DataFolderLike, get_datafolder
from datatrove.pipeline.base import PipelineStep
from datatrove.utils.logging import logger


GC_COMPONENTS = ("pos_ent", "con_ent", "dep_ent", "avg_dep_height", "avg_dep_dis")
GC_WEIGHTS = (1 / len(GC_COMPONENTS),) * len(GC_COMPONENTS)


def gc_score(normalized_gc, components=GC_COMPONENTS, weights=GC_WEIGHTS):
    return sum(normalized_gc[key] * weight for key, weight in zip(components, weights, strict=True))


class ProbabilityCalculator(PipelineStep):
    name = "Probability Calculator"

    def __init__(
        self,
        input_folder: DataFolderLike,
        output_folder: DataFolderLike,
        sample_token_rate: float = 0.2,
        rate_for_hard_sample: float = 0.4,
        gc_components: tuple[str, ...] | list[str] = GC_COMPONENTS,
        weights: tuple[float, ...] | list[float] = GC_WEIGHTS,
    ):
        super().__init__()
        self.input_folder = get_datafolder(input_folder)
        self.output_folder = get_datafolder(output_folder)
        self.sample_token_rate = sample_token_rate
        self.rate_for_hard_sample = rate_for_hard_sample
        self.gc_components = gc_components
        self.weights = weights

    def run(self, data: DocumentsPipeline = None, rank: int = 0, world_size: int = 1):
        with self.track_time():
            world_size = len(self.input_folder.glob("*.jsonl"))
            gc_data = []
            for rank in range(world_size):
                with self.input_folder.open(f"{rank:05d}.jsonl", mode="r") as input_file:
                    for doc_id, line in enumerate(input_file):
                        item = json.loads(line)
                        gc_data.append({
                            "rank": rank,
                            "doc_id": doc_id,
                            "token_count": item["token_count"],
                            "gc_score": gc_score(item["normalized_gc"], self.gc_components, self.weights),
                        })
            idxs = list(range(len(gc_data)))
            idxs.sort(key=lambda x: gc_data[x]["gc_score"])
            total_tokens = sum(x["token_count"] for x in gc_data)
            sample_tokens = int(total_tokens * self.sample_token_rate)
            logger.info(f"total_tokens: {total_tokens}, expected sample_tokens: {sample_tokens}")
            hard_sample_tokens = int(sample_tokens * self.rate_for_hard_sample)
            cdf_sample_tokens = sample_tokens - hard_sample_tokens

            # hard sample
            hard_sample_idx = len(idxs)
            cur_hard_sample_tokens = 0
            for i in range(len(idxs) - 1, -1, -1):
                if cur_hard_sample_tokens + gc_data[idxs[i]]["token_count"] > hard_sample_tokens:
                    break
                hard_sample_idx = i
                cur_hard_sample_tokens += gc_data[idxs[i]]["token_count"]

            hard_sample_probs = [{
                **gc_data[i],
                "prob": 1.0,
            } for i in idxs[hard_sample_idx:]] if hard_sample_idx < len(idxs) else []

            # cdf sample
            base_expected_tokens = 0
            total_tokens = sum(gc_data[idxs[i]]["token_count"] for i in range(hard_sample_idx))
            accumulated_tokens = 0
            for i in range(hard_sample_idx):
                accumulated_tokens += gc_data[idxs[i]]["token_count"]
                base_expected_tokens += accumulated_tokens / total_tokens * gc_data[idxs[i]]["token_count"]

            r = cdf_sample_tokens / base_expected_tokens if base_expected_tokens > 0 else 0
            # logger.info(f"r={r}")
            cdf_sample_probs = []
            accumulated_tokens = 0
            for i in range(hard_sample_idx):
                accumulated_tokens += gc_data[idxs[i]]["token_count"]
                cdf = accumulated_tokens / total_tokens
                cdf_sample_probs.append({
                    **gc_data[idxs[i]],
                    "prob": 1.0 if self.sample_token_rate == 1 else min(1, r * cdf),
                })

            prob_result = hard_sample_probs + cdf_sample_probs
            prob_result.sort(key=lambda x: (x["rank"], x["doc_id"]))
            rank_dict = {rank: [] for rank in range(world_size)}
            for item in prob_result:
                rank_dict[item["rank"]].append(item)
            for rank in rank_dict:
                rank_dict[rank].sort(key=lambda x: x["doc_id"])

            for rank, result in rank_dict.items():
                with self.output_folder.open(f"{rank:05d}.json", mode="w") as output_file:
                    json.dump([item["prob"] for item in result], output_file)


class GcAnnotator(PipelineStep):
    """Attach the scores for each document, preserving the original rank and row order."""

    name = "GC Annotator"
    type = "CDF-GC"

    def __init__(self, gc_folder: DataFolderLike, verify_scores: bool = False):
        super().__init__()
        self.gc_folder = get_datafolder(gc_folder)
        self.verify_scores = verify_scores

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1):
        with self.gc_folder.open(f"{rank:05d}.jsonl", mode="r") as scores:
            for row, (doc, line) in enumerate(zip(data, scores, strict=True), start=1):
                with self.track_time():
                    item = json.loads(line)
                    if self.verify_scores and any(
                        doc.metadata.get(key) != item[key] for key in ("token_count", "org_gc", "normalized_gc")
                    ):
                        raise ValueError(f"GC score mismatch in {rank:05d}.jsonl, row {row}")
                    doc.metadata["token_count"] = item["token_count"]
                    doc.metadata["org_gc"] = item["org_gc"]
                    doc.metadata["normalized_gc"] = item["normalized_gc"]
                    doc.metadata["gc_score"] = gc_score(item["normalized_gc"])
                yield doc


class ProbabilitySampler(GcAnnotator):
    name = "Probability Sampler"

    def __init__(
        self,
        prob_folder: DataFolderLike,
        gc_folder: DataFolderLike,
        seed: int = 42,
        verify_scores: bool = False,
    ):
        super().__init__(gc_folder, verify_scores)
        self.prob_folder = get_datafolder(prob_folder)
        self.seed = seed

    def run(self, data: DocumentsPipeline = None, rank: int = 0, world_size: int = 1):
        with self.prob_folder.open(f"{rank:05d}.json", mode="r") as prob_file:
            probs = json.load(prob_file)
        rng = random.Random(self.seed + rank)
        for doc, prob in zip(super().run(data, rank, world_size), probs, strict=True):
            if rng.random() < prob:
                yield doc
