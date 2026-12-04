#!/usr/bin/env python3
"""Step 4 - error analysis (missed / spurious / wrong-type) for all configurations.

Outputs (inside <workdir>/results): error_counts.csv, error_top_types.csv,
error_confusions.csv. Use these files to fill the error-analysis tables of the
paper instead of copying numbers by hand.
"""

import _bootstrap  # noqa: F401

import argparse
import os
import sys
from collections import Counter

import pandas as pd

from arabic_ner_eval.checkpoint import load_checkpoint
from arabic_ner_eval.errors import error_breakdown

EXPERIMENTS = ["llama-70b_zero", "llama-70b_few", "arabert_wojood"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--workdir", default="workdir")
    parser.add_argument("--top", type=int, default=10, help="rows to print per ranking")
    parser.add_argument("--show-examples", type=int, default=5, help="example errors to print for the few-shot run")
    args = parser.parse_args()

    ckpt_dir = os.path.join(args.workdir, "checkpoints")
    out_dir = os.path.join(args.workdir, "results")
    os.makedirs(out_dir, exist_ok=True)

    count_rows, type_rows, confusion_rows = [], [], []
    breakdowns = {}
    for name in EXPERIMENTS:
        rows = load_checkpoint(ckpt_dir, name)
        if not rows:
            print(f"ERROR: no checkpoint for {name}. Run steps 01 and 02 first.")
            return 1
        missed, spurious, wrong = error_breakdown(rows)
        breakdowns[name] = (missed, spurious, wrong)
        count_rows.append(
            {
                "experiment": name,
                "missed": len(missed),
                "spurious": len(spurious),
                "wrong_type": len(wrong),
                "total_errors": len(missed) + len(spurious) + len(wrong),
            }
        )
        for kind, counter in (
            ("missed", Counter(e["gold"]["type"] for e in missed)),
            ("spurious", Counter(e["pred"]["type"] for e in spurious)),
        ):
            for etype, count in counter.items():
                type_rows.append({"experiment": name, "kind": kind, "type": etype, "count": count})
        for (gold, pred), count in Counter((e["gold"]["type"], e["pred"]["type"]) for e in wrong).items():
            confusion_rows.append({"experiment": name, "gold": gold, "predicted": pred, "count": count})

        print("=" * 64)
        print(f" ERROR BREAKDOWN - {name}")
        print("=" * 64)
        print(f"Missed (FN):   {len(missed)}\nSpurious (FP): {len(spurious)}\nWrong type:    {len(wrong)}")
        print("Top missed types:   ", Counter(e["gold"]["type"] for e in missed).most_common(args.top))
        print("Top spurious types: ", Counter(e["pred"]["type"] for e in spurious).most_common(args.top))
        print(
            "Top confusions:     ",
            Counter((e["gold"]["type"], e["pred"]["type"]) for e in wrong).most_common(args.top),
        )
        print()

    pd.DataFrame(count_rows).to_csv(os.path.join(out_dir, "error_counts.csv"), index=False)
    pd.DataFrame(type_rows).to_csv(os.path.join(out_dir, "error_top_types.csv"), index=False)
    pd.DataFrame(confusion_rows).to_csv(os.path.join(out_dir, "error_confusions.csv"), index=False)
    print(pd.DataFrame(count_rows).to_string(index=False))

    # A few concrete examples from the few-shot run, for qualitative inspection.
    missed, spurious, wrong = breakdowns["llama-70b_few"]
    print("\n--- Example errors (llama-70b_few) ---")
    for label, items in (("missed", missed), ("spurious", spurious), ("wrong type", wrong)):
        print(f"\n[{label}]")
        for e in items[: args.show_examples]:
            if label == "missed":
                print(f"  gold {e['gold']['type']:<9} '{e['gold']['text']}'")
            elif label == "spurious":
                print(f"  pred {e['pred']['type']:<9} '{e['pred']['text']}'")
            else:
                print(f"  '{e['gold']['text']}': gold {e['gold']['type']} -> pred {e['pred']['type']}")
    print(f"\nSaved CSV files to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
