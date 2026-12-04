"""Loading of the official SinaLab Wojood flat-NER prediction file.

The file has three tab-separated columns per line (``token  gold_tag
predicted_tag``) and uses blank lines to separate sentences. It therefore
provides, in a single artifact, the gold annotations *and* the predictions of
the fine-tuned AraBERT baseline, which guarantees that the baseline numbers are
exactly those of the dataset authors.
"""

from collections import Counter
from typing import Dict, List, Set


def parse_predictions_file(path: str) -> List[Dict]:
    """Parse a 3-column ``token / gold / pred`` file into a list of sentences.

    Returns a list of dictionaries with the keys ``tokens``, ``gold`` and
    ``pred`` (all lists of equal length). A header line starting with
    ``Token`` (as in the official file) is skipped.
    """
    sentences: List[Dict] = []
    tokens: List[str] = []
    gold: List[str] = []
    pred: List[str] = []

    def flush() -> None:
        nonlocal tokens, gold, pred
        if tokens:
            sentences.append({"tokens": tokens, "gold": gold, "pred": pred})
        tokens, gold, pred = [], [], []

    with open(path, encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle):
            line = raw.rstrip("\n")
            if line_no == 0 and line.startswith("Token"):
                continue  # header row
            if not line.strip():
                flush()
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) >= 3:
                tokens.append(parts[0])
                gold.append(parts[1])
                pred.append(parts[2])
    flush()
    return sentences


def entity_types_in(tag_sequences: List[List[str]]) -> List[str]:
    """Sorted list of entity types (BIO prefixes stripped) used in the tags."""
    types: Set[str] = set()
    for tags in tag_sequences:
        for tag in tags:
            if tag != "O":
                types.add(tag.split("-")[-1])
    return sorted(types)


def token_counts_per_type(tag_sequences: List[List[str]]) -> Counter:
    """Count tagged *tokens* (both ``B-`` and ``I-``) per entity type."""
    counts: Counter = Counter()
    for tags in tag_sequences:
        for tag in tags:
            if tag != "O":
                counts[tag.split("-")[-1]] += 1
    return counts
