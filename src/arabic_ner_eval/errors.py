"""Error decomposition into missed, spurious and wrong-type entities."""

from typing import Dict, List, Tuple

from .bio import bio_to_entities


def error_breakdown(preds: List[Dict]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Decompose the errors of one configuration.

    * **missed** - a gold span with no predicted span of identical boundaries;
    * **spurious** - a predicted span with no gold span of identical boundaries;
    * **wrong type** - identical boundaries but a different entity type.

    Rows whose gold and predicted tag sequences differ in length are skipped.
    """
    missed: List[Dict] = []
    spurious: List[Dict] = []
    wrong_type: List[Dict] = []
    for row in preds:
        if len(row["true_tags"]) != len(row["pred_tags"]):
            continue
        sentence = " ".join(row["tokens"])
        gold = {(g["start"], g["end"]): g for g in bio_to_entities(row["tokens"], row["true_tags"])}
        pred = {(p["start"], p["end"]): p for p in bio_to_entities(row["tokens"], row["pred_tags"])}
        for span, g in gold.items():
            if span not in pred:
                missed.append({"gold": g, "sentence": sentence})
            elif pred[span]["type"] != g["type"]:
                wrong_type.append({"gold": g, "pred": pred[span], "sentence": sentence})
        for span, p in pred.items():
            if span not in gold:
                spurious.append({"pred": p, "sentence": sentence})
    return missed, spurious, wrong_type
