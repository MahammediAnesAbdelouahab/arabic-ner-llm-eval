"""End-to-end test on synthetic data with a fake (offline) LLM client."""

import json
import os
import re
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd

from arabic_ner_eval.bio import bio_to_entities
from arabic_ner_eval.checkpoint import load_checkpoint
from arabic_ner_eval.llm import call_llm, run_experiment
from arabic_ner_eval.metrics import overall_metrics

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCRIPTS = os.path.join(ROOT, "scripts")


def run_script(name, *args):
    result = subprocess.run(
        [sys.executable, os.path.join(SCRIPTS, name), *args],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


class FakeClient:
    """Mimics ``client.chat.completions.create``; answers with gold entities minus OCC."""

    def __init__(self, gold_by_text, fail_first=False):
        self.gold_by_text = gold_by_text
        self.calls = 0
        self._fail_first = fail_first
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages, temperature, max_tokens):
        self.calls += 1
        if self._fail_first and self.calls == 1:
            raise RuntimeError("429 Too Many Requests, please try again in 1ms")
        prompt = messages[0]["content"]
        # The input text follows the LAST Arabic "Text:" label (few-shot prompts contain earlier
        # ones inside the demonstrations) and precedes the final cue of either template.
        tail = prompt.rsplit("النص:", 1)[1]
        text = re.sub(r"\s*(?:JSON:|الإجابة:)\s*$", "", tail).strip()
        entities = [
            {"text": e["text"], "type": e["type"].lower()}  # lower-case on purpose
            for e in self.gold_by_text.get(text, [])
            if e["type"] != "OCC"
        ]
        content = "```json\n" + json.dumps({"entities": entities}, ensure_ascii=False) + "\n```"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_full_pipeline(tmp_path, predictions_file, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)
    work = str(tmp_path / "work")

    # Step 1: sample + baseline checkpoint.
    out = run_script("01_prepare_eval_set.py", "--workdir", work, "--predictions", predictions_file, "--n-eval", "60")
    assert "Baseline on the sample" in out
    eval_set = json.load(open(os.path.join(work, "eval", "eval_set_n60_seed42.json"), encoding="utf-8"))
    few_shot = json.load(open(os.path.join(work, "eval", "few_shot_seed42.json"), encoding="utf-8"))
    assert len(eval_set) == 60 and len(few_shot) == 3
    ckpt_dir = os.path.join(work, "checkpoints")
    assert len(load_checkpoint(ckpt_dir, "arabert_wojood")) == 60

    # Running step 1 again without --force must not touch anything.
    assert "Already prepared" in run_script("01_prepare_eval_set.py", "--workdir", work, "--predictions", predictions_file, "--n-eval", "60")

    # Step 2 (in-process, fake client): the first request fails once to exercise the retry path.
    gold_by_text = {" ".join(s["tokens"]): bio_to_entities(s["tokens"], s["tags"]) for s in eval_set}
    types = sorted({t.split("-")[-1] for s in eval_set for t in s["tags"] if t != "O"})
    client = FakeClient(gold_by_text, fail_first=True)
    zero = run_experiment(client, eval_set, ckpt_dir, "llama-70b_zero", "zero-shot", types)
    few = run_experiment(client, eval_set, ckpt_dir, "llama-70b_few", "few-shot", types, few_shot=few_shot)
    assert len(zero) == len(few) == 60
    assert client.calls == 121  # 120 sentences + 1 retried failure

    # Resuming a finished experiment performs no new API calls.
    run_experiment(client, eval_set, ckpt_dir, "llama-70b_zero", "zero-shot", types)
    assert client.calls == 121

    # The fake LLM never predicts OCC, so its F1 is high but below 1; the baseline is imperfect too.
    for rows in (zero, few):
        assert 0.5 < overall_metrics(rows)["f1"] < 1.0
    assert 0.5 < overall_metrics(load_checkpoint(ckpt_dir, "arabert_wojood"))["f1"] < 1.0

    # Steps 3 and 4 produce their output files.
    run_script("03_evaluate.py", "--workdir", work)
    run_script("04_error_analysis.py", "--workdir", work)
    results = os.path.join(work, "results")
    for name in ("metrics_overall.csv", "metrics_per_type.csv", "metrics_rare_vs_common.csv", "f1_final.png",
                 "error_counts.csv", "error_top_types.csv", "error_confusions.csv"):
        assert os.path.exists(os.path.join(results, name)), name

    counts = pd.read_csv(os.path.join(results, "error_counts.csv")).set_index("experiment")
    assert (counts["total_errors"] == counts["missed"] + counts["spurious"] + counts["wrong_type"]).all()
    assert counts.loc["llama-70b_zero", "missed"] > 0  # OCC entities are always missed by the fake model


def test_call_llm_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)

    class AlwaysFails:
        chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_: (_ for _ in ()).throw(RuntimeError("boom"))))

    assert call_llm(AlwaysFails(), "hi", max_retries=3) is None
