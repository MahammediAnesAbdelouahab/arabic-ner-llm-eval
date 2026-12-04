"""Shared fixtures: a small synthetic corpus in the SinaLab 3-column format."""

import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

TYPES = ["PERS", "ORG", "GPE", "LOC", "DATE", "OCC", "CURR"]


def make_sentences(n=300, seed=0):
    """Synthetic sentences: random tokens with random single/multi-token entities."""
    rng = random.Random(seed)
    sentences = []
    for s in range(n):
        tokens, gold = [], []
        for _ in range(rng.randint(6, 18)):
            if rng.random() < 0.25:
                etype = rng.choice(TYPES[:5]) if rng.random() < 0.9 else rng.choice(TYPES[5:])
                length = rng.randint(1, 2)
                for k in range(length):
                    tokens.append(f"w{s}_{len(tokens)}")
                    gold.append(("B-" if k == 0 else "I-") + etype)
            else:
                tokens.append(f"w{s}_{len(tokens)}")
                gold.append("O")
        # Baseline "prediction": gold with ~10% of tags blanked out.
        pred = [t if rng.random() > 0.1 else "O" for t in gold]
        sentences.append({"tokens": tokens, "gold": gold, "pred": pred})
    return sentences


@pytest.fixture
def sentences():
    return make_sentences()


@pytest.fixture
def predictions_file(tmp_path, sentences):
    """Write the synthetic corpus as a SinaLab-style predictions file (with header)."""
    path = tmp_path / "predictions.txt"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("Token\tGold\tPrediction\n")
        for sent in sentences:
            for tok, g, p in zip(sent["tokens"], sent["gold"], sent["pred"]):
                handle.write(f"{tok}\t{g}\t{p}\n")
            handle.write("\n")
    return str(path)
