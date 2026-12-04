import pytest

from arabic_ner_eval.errors import error_breakdown
from arabic_ner_eval.metrics import macro_f1_over, overall_metrics, per_type_report, split_rare_common


def row(tokens, true, pred):
    return {"idx": 0, "tokens": tokens, "true_tags": true, "pred_tags": pred}


def test_perfect_prediction():
    rows = [row(["a", "b", "c"], ["B-PERS", "I-PERS", "O"], ["B-PERS", "I-PERS", "O"])]
    m = overall_metrics(rows)
    assert (m["precision"], m["recall"], m["f1"]) == (1.0, 1.0, 1.0)


def test_exact_span_and_type_matching():
    # Gold has 2 entities; prediction gets the first right, the second with the wrong type.
    rows = [row(["a", "b", "c"], ["B-PERS", "O", "B-ORG"], ["B-PERS", "O", "B-GPE"])]
    m = overall_metrics(rows)
    assert m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(0.5)


def test_rows_with_length_mismatch_are_ignored():
    rows = [row(["a"], ["B-PERS"], ["B-PERS"]), row(["a", "b"], ["B-PERS", "O"], ["B-PERS"])]
    assert overall_metrics(rows)["n_valid"] == 1


def test_per_type_report_and_macro():
    rows = [row(["a", "b"], ["B-PERS", "B-ORG"], ["B-PERS", "O"])]
    report = per_type_report(rows)
    assert report["PERS"]["f1-score"] == 1.0 and report["ORG"]["f1-score"] == 0.0
    assert macro_f1_over(report, ["PERS", "ORG"]) == 0.5
    assert macro_f1_over(report, []) == 0.0
    assert macro_f1_over(report, ["UNSEEN"]) == 0.0


def test_rare_common_split_counts_tokens_not_mentions():
    # One 25-token LOC entity (B + 24 I) vs. 19 single-token ORG mentions.
    tokens = ["t"] * 25 + ["u"] * 19
    true = ["B-LOC"] + ["I-LOC"] * 24 + ["B-ORG"] * 19
    rare, common, counts = split_rare_common([row(tokens, true, true)], threshold=20)
    assert counts["LOC"] == 25 and counts["ORG"] == 19
    assert common == {"LOC"} and rare == {"ORG"}


def test_error_breakdown_categories():
    tokens = ["a", "b", "c", "d"]
    true = ["B-PERS", "O", "B-ORG", "O"]
    pred = ["B-PERS", "B-LOC", "B-GPE", "O"]  # ok, spurious LOC, wrong-type ORG->GPE
    missed, spurious, wrong = error_breakdown([row(tokens, true, pred)])
    assert (len(missed), len(spurious), len(wrong)) == (0, 1, 1)
    assert spurious[0]["pred"]["type"] == "LOC"
    assert (wrong[0]["gold"]["type"], wrong[0]["pred"]["type"]) == ("ORG", "GPE")

    missed, spurious, wrong = error_breakdown([row(tokens, true, ["O"] * 4)])
    assert (len(missed), len(spurious), len(wrong)) == (2, 0, 0)
