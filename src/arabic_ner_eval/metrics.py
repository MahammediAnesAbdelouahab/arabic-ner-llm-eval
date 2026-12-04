"""Entity-level metrics (seqeval, exact span + exact type match)."""

from typing import Dict, Iterable, List, Set

import numpy as np
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

from .data import token_counts_per_type

RARE_THRESHOLD = 20  # a type is "rare" if it has fewer gold-tagged tokens than this


def _valid_pairs(preds: List[Dict]):
    """Gold/predicted tag sequences, skipping rows whose lengths disagree."""
    y_true, y_pred = [], []
    for row in preds:
        if len(row["true_tags"]) == len(row["pred_tags"]):
            y_true.append(row["true_tags"])
            y_pred.append(row["pred_tags"])
    return y_true, y_pred


def overall_metrics(preds: List[Dict]) -> Dict:
    """Micro-averaged entity-level precision, recall and F1."""
    y_true, y_pred = _valid_pairs(preds)
    return {
        "n_valid": len(y_true),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def per_type_report(preds: List[Dict]) -> Dict:
    """Per-type precision / recall / F1 / support as a seqeval report dictionary."""
    y_true, y_pred = _valid_pairs(preds)
    return classification_report(y_true, y_pred, output_dict=True, zero_division=0)


def split_rare_common(preds: List[Dict], threshold: int = RARE_THRESHOLD):
    """Split entity types into rare and common ones.

    Counts are computed on the gold tags of the evaluation sample and count
    tagged *tokens* (both ``B-`` and ``I-`` tags), not entity mentions.
    """
    counts = token_counts_per_type([row["true_tags"] for row in preds])
    rare = {t for t, c in counts.items() if c < threshold}
    common = {t for t, c in counts.items() if c >= threshold}
    return rare, common, counts


def macro_f1_over(report: Dict, types: Iterable[str]) -> float:
    """Macro-averaged F1 over a set of types (0 if the set is empty)."""
    types = list(types)
    if not types:
        return 0.0
    return float(np.mean([report.get(t, {}).get("f1-score", 0.0) for t in types]))
