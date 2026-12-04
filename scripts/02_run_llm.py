#!/usr/bin/env python3
"""Step 2 - run the LLM configurations (zero-shot and/or few-shot) via the Groq API.

Progress is checkpointed after every sentence, so the script can simply be
re-run after an interruption (for example a rate limit) and it will resume.
The API key is read from the GROQ_API_KEY environment variable.
"""

import _bootstrap  # noqa: F401

import argparse
import json
import os
import sys

from arabic_ner_eval.data import entity_types_in
from arabic_ner_eval.llm import DEFAULT_MODEL, make_client, run_experiment
from arabic_ner_eval.prompts import missing_descriptions

EXPERIMENTS = {"zero": ("llama-70b_zero", "zero-shot"), "few": ("llama-70b_few", "few-shot")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--workdir", default="workdir")
    parser.add_argument("--n-eval", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["zero", "few", "both"], default="both")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Groq model id (default: {DEFAULT_MODEL})")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--sleep", type=float, default=0.3, help="pause between requests in seconds")
    args = parser.parse_args()

    eval_file = os.path.join(args.workdir, "eval", f"eval_set_n{args.n_eval}_seed{args.seed}.json")
    shot_file = os.path.join(args.workdir, "eval", f"few_shot_seed{args.seed}.json")
    ckpt_dir = os.path.join(args.workdir, "checkpoints")
    if not os.path.exists(eval_file):
        print("ERROR: evaluation set not found. Run scripts/01_prepare_eval_set.py first.")
        return 1

    with open(eval_file, encoding="utf-8") as handle:
        eval_set = json.load(handle)
    with open(shot_file, encoding="utf-8") as handle:
        few_shot = json.load(handle)

    entity_types = entity_types_in([s["tags"] for s in eval_set])
    undocumented = missing_descriptions(entity_types)
    if undocumented:
        print(f"WARNING: no prompt description for types {undocumented}; they appear as bare names.")

    client = make_client()
    modes = ["zero", "few"] if args.mode == "both" else [args.mode]
    for key in modes:
        exp_name, mode = EXPERIMENTS[key]
        run_experiment(
            client,
            eval_set,
            ckpt_dir,
            exp_name,
            mode,
            entity_types,
            few_shot=few_shot if mode == "few-shot" else None,
            model_name=args.model,
            max_tokens=args.max_tokens,
            sleep=args.sleep,
        )
    print("\nDone. Next: python scripts/03_evaluate.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
