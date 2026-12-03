"""Feed decision-point pairs to tinker-cookbook's DPO trainer.

``train_dpo`` reads each batch as chosen, rejected, chosen, rejected, ... and sums weighted
log-probabilities per sequence, so the weights here are 1 on the tokens after the shared part
and 0 everywhere else.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import chz
import tinker
import torch
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.supervised.types import ChatDatasetBuilder, SupervisedDataset

from pairs import sequences


def load_pairs(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def save_pairs(path: Path, pairs: list[dict]) -> None:
    path.write_text("".join(json.dumps(pair) + "\n" for pair in pairs))


def _datum(tokens: list[int], scored: int, max_length: int | None) -> tinker.Datum:
    weights = torch.zeros(len(tokens))
    weights[len(tokens) - scored :] = 1.0
    model_input = tinker.ModelInput.from_ints(tokens)
    return datum_from_model_input_weights(model_input, weights, max_length, reduction="none")


def pair_datums(pair: dict, max_length: int | None = None) -> list[tinker.Datum]:
    chosen, rejected = sequences(pair)
    if max_length is not None and max(len(chosen), len(rejected)) > max_length:
        raise ValueError(f"{pair['pair_id']} is longer than {max_length} tokens")
    return [
        _datum(chosen, len(pair["chosen"]), max_length),
        _datum(rejected, len(pair["rejected"]), max_length),
    ]


class PairDataset(SupervisedDataset):
    def __init__(self, pairs: list[dict], batch_size: int, max_length: int | None) -> None:
        self.pairs = list(pairs)
        self.batch_size = batch_size
        self.max_length = max_length

    def __len__(self) -> int:
        return math.ceil(len(self.pairs) / self.batch_size)

    def set_epoch(self, seed: int = 0) -> None:
        random.Random(seed).shuffle(self.pairs)

    def get_batch(self, index: int) -> list[tinker.Datum]:
        batch = self.pairs[index * self.batch_size : (index + 1) * self.batch_size]
        return [datum for pair in batch for datum in pair_datums(pair, self.max_length)]


@chz.chz
class PairDatasetBuilder(ChatDatasetBuilder):
    pairs_path: str

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset | None]:
        config = self.common_config
        return PairDataset(load_pairs(self.pairs_path), config.batch_size, config.max_length), None
