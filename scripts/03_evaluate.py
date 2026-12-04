#!/usr/bin/env python3
"""Step 3 - compute overall, per-type and rare-vs-common metrics from the checkpoints.

Outputs (inside <workdir>/results): metrics_overall.csv, metrics_per_type.csv,
metrics_rare_vs_common.csv and f1_final.png.
"""

import _bootstrap  # noqa: F401

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import pandas as pd

from arabic_ner_eval.checkpoint import load_checkpoint
from arabic_ner_eval.data import entity_types_in
from arabic_ner_eval.metrics import (
    RARE_THRESHOLD,
    macro_f1_over,
    overall_metrics,
    per_type_report,
    split_rare_common,
)

EXPERIMENTS = ["llama-70b_zero", "llama-70b_few", "arabert_wojood"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--workdir", default="workdir")
    parser.add_argument("--rare-threshold", type=int, default=RARE_THRESHOLD)
    args = parser.parse_args()

    ckpt_dir = os.path.join(args.workdir, "checkpoints")
    out_dir = os.path.join(args.workdir, "results")
    os.makedirs(out_dir, exist_ok=True)

    results = {name: load_checkpoint(ckpt_dir, name) for name in EXPERIMENTS}
    missing = [name for name, rows in results.items() if not rows]
    if missing:
        print(f"ERROR: no checkpoint for {missing}. Run steps 01 and 02 first.")
        return 1

    # Overall metrics.
    overall = pd.DataFrame(
        [{"experiment": name, **overall_metrics(rows)} for name, rows in results.items()]
    )[["experiment", "n_valid", "precision", "recall", "f1"]]
    overall = overall.sort_values("f1", ascending=False).reset_index(drop=True)
    print("\n=== OVERALL ===")
    print(overall.round(3).to_string(index=False))

    # Per-type reports.
    reports = {name: per_type_report(rows) for name, rows in results.items()}
    types = entity_types_in([r["true_tags"] for r in results["arabert_wojood"]])
    per_type = pd.DataFrame(
        {name: {t: reports[name].get(t, {}).get("f1-score", 0.0) for t in types} for name in EXPERIMENTS}
    ).round(3)
    support = {t: int(reports["arabert_wojood"].get(t, {}).get("support", 0)) for t in types}
    per_type.insert(0, "support", pd.Series(support))
    per_type = per_type.sort_values("support", ascending=False)
    print("\n=== PER-TYPE F1 (support = gold entity mentions in the sample) ===")
    print(per_type.to_string())

    # Rare vs common types (token-count threshold on the evaluation sample).
    rare, common, counts = split_rare_common(results["arabert_wojood"], args.rare_threshold)
    rare_rows = []
    for name in EXPERIMENTS:
        rare_f1 = macro_f1_over(reports[name], rare)
        common_f1 = macro_f1_over(reports[name], common)
        rare_rows.append(
            {
                "experiment": name,
                "rare_macro_F1": round(rare_f1, 3),
                "common_macro_F1": round(common_f1, 3),
                "gap": round(common_f1 - rare_f1, 3),
            }
        )
    rare_df = pd.DataFrame(rare_rows)
    print(f"\n=== RARE vs COMMON (rare = fewer than {args.rare_threshold} gold-tagged tokens in the sample) ===")
    print(f"Rare types:   {sorted(rare)}")
    print(f"Common types: {sorted(common)}")
    print(rare_df.to_string(index=False))

    # Headline gap.
    f1 = overall.set_index("experiment")["f1"]
    best_llm = max(f1["llama-70b_zero"], f1["llama-70b_few"])
    print(f"\nGap (baseline - best LLM): {(f1['arabert_wojood'] - best_llm) * 100:.1f} F1 points")

    # Save tables and figure.
    overall.to_csv(os.path.join(out_dir, "metrics_overall.csv"), index=False)
    per_type.to_csv(os.path.join(out_dir, "metrics_per_type.csv"))
    rare_df.to_csv(os.path.join(out_dir, "metrics_rare_vs_common.csv"), index=False)

    plt.figure(figsize=(7, 4))
    colors = ["#c0392b" if "arabert" in e else "#2980b9" for e in overall["experiment"]]
    plt.bar(overall["experiment"], overall["f1"], color=colors)
    plt.ylabel("Entity-level F1")
    plt.ylim(0, 1)
    plt.title("LLMs vs AraBERT-Wojood on Wojood NER")
    for i, value in enumerate(overall["f1"]):
        plt.text(i, value + 0.01, f"{value:.3f}", ha="center", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "f1_final.png"), dpi=150, bbox_inches="tight")
    print(f"\nSaved tables and figure to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
