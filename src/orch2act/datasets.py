"""Bundled outcomes from the paper's LLM routing study (S5)."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from .sequential import enumerate_sequences


@dataclass(frozen=True)
class LLMRouting:
    """Three Qwen2.5-Instruct models answering GSM8K problems in three segments, a model chosen for each segment.

    Every one of the 27 model sequences was generated in full for each of 1,400 problems: 400 ``selection`` and 400
    ``evaluation`` problems from the GSM8K training split and 600 ``fresh`` ones from its test split.

    correct   bool, (problems, 27): final answer right
    compute   float, (problems, 27): generated tokens x billions of parameters
    logprob   float, (problems, 12): mean token log-probability of the last segment after the first one (columns
              0-2: model used) or the first two segments (columns 3-11: base-3 digits of the two models)
    """

    models: list[str]
    sequences: np.ndarray
    problem: np.ndarray
    split: np.ndarray
    correct: np.ndarray
    compute: np.ndarray
    logprob: np.ndarray

    PRICE = 0.0002  # utility per token per billion parameters at cost_weight 1, as in the paper

    def utility(self, cost_weight=1.0) -> np.ndarray:
        """Correctness minus priced compute for all 27 sequences."""
        return self.correct - cost_weight * self.PRICE * self.compute

    def one_model(self, split=None):
        """(rewards, costs) of using one model throughout: the one-shot routing table, problems x models."""
        cols = [int(np.flatnonzero((self.sequences == e).all(axis=1))[0]) for e in range(3)]
        rows = slice(None) if split is None else self.split == split
        return self.correct[rows][:, cols].astype(float), self.PRICE * self.compute[rows][:, cols]


def load_llm_routing() -> LLMRouting:
    """Load the bundled LLM routing outcomes (no download)."""
    with (files("orch2act") / "data" / "llm_routing_gsm8k.npz").open("rb") as f:
        z = np.load(f, allow_pickle=False)
        d = {k: z[k] for k in z.files}
    n = len(d["problem"])
    return LLMRouting(
        models=["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B"],
        sequences=enumerate_sequences(3, 3),
        problem=d["problem"],
        split=d["split"],
        correct=np.unpackbits(d["correct"], axis=1, count=27).astype(bool).reshape(n, 27),
        compute=d["half_compute"] / 2.0,
        logprob=d["logprob"].astype(float),
    )
