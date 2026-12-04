#!/usr/bin/env python3
"""Step 1 - build the evaluation sample, few-shot examples and baseline checkpoint.

Input : the official SinaLab ``predictions.txt`` (token / gold tag / AraBERT tag).
Output (inside --workdir):
    eval/eval_set_n{N}_seed{S}.json     evaluation sentences (tokens + gold tags)
    eval/few_shot_seed{S}.json          the demonstration sentences
    eval/eval_indices_n{N}_seed{S}.json corpus indices of the sampled sentences
    checkpoints/arabert_wojood.jsonl    baseline predictions for the sample
"""

import _bootstrap  # noqa: F401  (adds ../src to sys.path)

import argparse
import glob
import json
import os
import sys

from arabic_ner_eval.bio import bio_to_entities, entities_to_bio
from arabic_ner_eval.checkpoint import append_checkpoint, load_checkpoint
from arabic_ner_eval.data import entity_types_in, parse_predictions_file
from arabic_ner_eval.metrics import overall_metrics
from arabic_ner_eval.sampling import select_few_shot_examples, stratified_sample

BASELINE_EXP = "arabert_wojood"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--workdir", default="workdir", help="working directory (default: ./workdir)")
    parser.add_argument(
        "--predictions",
        default=None,
        help="path to predictions.txt (default: <workdir>/data/sinalab_predictions.txt)",
    )
    parser.add_argument("--n-eval", type=int, default=300, help="number of evaluation sentences")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--n-shots", type=int, default=3, help="number of few-shot examples")
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing outputs (this also deletes ALL existing checkpoints)",
    )
    args = parser.parse_args()

    pred_path = args.predictions or os.path.join(args.workdir, "data", "sinalab_predictions.txt")
    eval_dir = os.path.join(args.workdir, "eval")
    ckpt_dir = os.path.join(args.workdir, "checkpoints")
    eval_file = os.path.join(eval_dir, f"eval_set_n{args.n_eval}_seed{args.seed}.json")
    shot_file = os.path.join(eval_dir, f"few_shot_seed{args.seed}.json")
    idx_file = os.path.join(eval_dir, f"eval_indices_n{args.n_eval}_seed{args.seed}.json")

    if not os.path.exists(pred_path):
        print(f"ERROR: predictions file not found: {pred_path}\nSee data/README.md for the download link.")
        return 1
    if os.path.exists(eval_file) and not args.force:
        print(f"Already prepared ({eval_file}). Use --force to regenerate (deletes checkpoints).")
        return 0

    sentences = parse_predictions_file(pred_path)
    print(f"Parsed {len(sentences)} sentences ({sum(len(s['tokens']) for s in sentences):,} tokens)")

    # 1) Stratified evaluation sample (70% rarity-weighted, 30% uniform).
    eval_indices = stratified_sample(
        [s["gold"] for s in sentences], n_eval=args.n_eval, seed=args.seed
    )
    eval_set = [{"tokens": sentences[i]["tokens"], "tags": sentences[i]["gold"]} for i in eval_indices]

    # 2) Few-shot demonstrations from outside the sample.
    few_shot = select_few_shot_examples(sentences, eval_indices, k=args.n_shots)
    entity_types = entity_types_in([s["tags"] for s in eval_set])
    print(f"Evaluation sample: {len(eval_set)} sentences, {len(entity_types)} entity types")
    print(f"Few-shot examples: {len(few_shot)}")
    print(f"Entity types: {entity_types}")

    os.makedirs(eval_dir, exist_ok=True)
    for path, payload in ((eval_file, eval_set), (shot_file, few_shot), (idx_file, eval_indices)):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=1)
        print(f"Saved {path}")

    # 3) The sample changed, so old checkpoints are stale.
    os.makedirs(ckpt_dir, exist_ok=True)
    for path in glob.glob(os.path.join(ckpt_dir, "*.jsonl")):
        os.remove(path)
        print(f"Removed stale checkpoint {os.path.basename(path)}")

    # 4) Baseline checkpoint from the official AraBERT predictions (no model is run).
    allowed = set(entity_types)
    for idx, i in enumerate(eval_indices):
        tokens = sentences[i]["tokens"]
        entities = [e for e in bio_to_entities(tokens, sentences[i]["pred"]) if e["type"] in allowed]
        append_checkpoint(
            ckpt_dir,
            BASELINE_EXP,
            {
                "idx": idx,
                "tokens": tokens,
                "true_tags": sentences[i]["gold"],
                "pred_tags": entities_to_bio(tokens, entities, allowed),
                "pred_entities": entities,
                "raw_output": None,
            },
        )

    metrics = overall_metrics(load_checkpoint(ckpt_dir, BASELINE_EXP))
    print(
        f"\nBaseline on the sample: P={metrics['precision']:.3f} "
        f"R={metrics['recall']:.3f} F1={metrics['f1']:.3f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
