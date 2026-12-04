"""Stratified evaluation sampling and few-shot example selection.

The sampling is deterministic given the seed and reproduces the procedure used
in the paper: 70% of the evaluation sentences are drawn with probability
proportional to a *rarity score* (so rare entity types are over-represented),
and the remaining 30% are drawn uniformly at random from the other sentences.
"""

import random
from collections import Counter
from typing import Dict, List, Set, Tuple

import numpy as np


def _sentence_type_sets(gold_tag_sequences: List[List[str]]) -> List[Set[str]]:
    """Set of entity types present in each sentence."""
    return [{t.split("-")[-1] for t in tags if t != "O"} for tags in gold_tag_sequences]


def rarity_scores(gold_tag_sequences: List[List[str]]) -> np.ndarray:
    """Rarity score of each sentence.

    ``type_freq[t]`` is the number of *sentences* that contain type ``t``. The
    score of a sentence is the maximum of ``1 / type_freq[t]`` over the types it
    contains (0 for sentences without entities).
    """
    sent_types = _sentence_type_sets(gold_tag_sequences)
    type_freq: Counter = Counter()
    for types in sent_types:
        for t in types:
            type_freq[t] += 1
    return np.array(
        [max((1.0 / type_freq[t] for t in types), default=0) for types in sent_types]
    )


def stratified_sample(
    gold_tag_sequences: List[List[str]],
    n_eval: int = 300,
    rare_fraction: float = 0.7,
    seed: int = 42,
) -> List[int]:
    """Return the sorted indices of the evaluation sentences.

    Both the ``random`` module and NumPy's global generator are seeded
    immediately before sampling, exactly as in the original experiment.
    """
    random.seed(seed)
    np.random.seed(seed)

    n_total = len(gold_tag_sequences)
    n_rare = int(rare_fraction * n_eval)
    n_rand = n_eval - n_rare

    scores = rarity_scores(gold_tag_sequences)
    probs = scores / scores.sum() if scores.sum() > 0 else None

    rare_idx = list(np.random.choice(n_total, size=n_rare, replace=False, p=probs))
    rare_set = set(rare_idx)
    remaining = [i for i in range(n_total) if i not in rare_set]
    rand_idx = random.sample(remaining, min(n_rand, len(remaining)))
    # Plain ints (NumPy returns int64, which is not JSON serializable).
    return sorted(int(i) for i in (rare_set | set(rand_idx)))


def select_few_shot_examples(
    sentences: List[Dict],
    eval_indices: List[int],
    k: int = 3,
) -> List[Dict]:
    """Pick ``k`` demonstration sentences from outside the evaluation sample.

    Candidates contain between 1 and 4 distinct entity types and have between 5
    and 25 tokens. They are ranked by their number of distinct entity types
    (descending; ties keep corpus order) and the top ``k`` are returned as
    ``{"tokens": ..., "tags": ...}`` dictionaries.
    """
    eval_set = set(eval_indices)
    scored: List[Tuple[int, Dict]] = []
    for i, sent in enumerate(sentences):
        if i in eval_set:
            continue
        types = {t.split("-")[-1] for t in sent["gold"] if t != "O"}
        if 1 <= len(types) <= 4 and 5 <= len(sent["tokens"]) <= 25:
            scored.append((len(types), {"tokens": sent["tokens"], "tags": sent["gold"]}))
    scored.sort(key=lambda x: -x[0])
    return [s for _, s in scored[:k]]
