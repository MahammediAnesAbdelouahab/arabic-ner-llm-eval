"""Groq API client helpers, output parsing and the resumable experiment runner."""

import json
import os
import re
import time
from typing import Dict, List, Optional, Set

from .bio import entities_to_bio
from .checkpoint import append_checkpoint, load_checkpoint
from .prompts import build_few_shot_prompt, build_zero_shot_prompt

DEFAULT_MODEL = "llama-3.3-70b-versatile"

_RATE_RE = re.compile(r"try again in ([\d.]+)([ms])", re.IGNORECASE)
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def make_client(api_key: Optional[str] = None):
    """Create a Groq client; the key is read from ``GROQ_API_KEY`` by default."""
    from groq import Groq  # imported lazily so the rest of the package has no hard dependency

    api_key = api_key or os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Set the GROQ_API_KEY environment variable (or pass api_key).")
    return Groq(api_key=api_key)


def _sleep_from_error(message: str, fallback: float) -> float:
    """Extract the wait time suggested by a Groq rate-limit error, if present."""
    match = _RATE_RE.search(message or "")
    if match:
        value, unit = float(match.group(1)), match.group(2).lower()
        seconds = value if unit == "s" else value / 1000.0
        return max(seconds + 0.5, 1.0)
    return fallback


def call_llm(
    client,
    prompt: str,
    model_name: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    max_retries: int = 8,
) -> Optional[str]:
    """Send one prompt and return the text answer (``None`` if all retries fail).

    Rate-limit errors wait for the delay suggested by the API; other errors use
    exponential back-off. Waits are capped at 60 seconds.
    """
    delay = 1.0
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content
        except Exception as exc:  # noqa: BLE001 - any API failure triggers a retry
            message = str(exc)
            is_rate = "rate" in message.lower() or "429" in message or "too many" in message.lower()
            wait = _sleep_from_error(message, delay) if is_rate else delay
            wait = min(wait, 60.0)
            print(
                f"  [retry {attempt + 1}/{max_retries}] "
                f"{'rate-limit' if is_rate else 'error'} - waiting {wait:.1f}s. {message[:100]}"
            )
            time.sleep(wait)
            delay = min(delay * 2, 60.0)
    return None


def parse_llm_output(raw: Optional[str]) -> List[Dict]:
    """Parse the model answer into ``[{"text": ..., "type": ...}, ...]``.

    The parser strips Markdown code fences, extracts the outermost JSON object,
    tolerates trailing commas, and returns an empty list when nothing valid can
    be recovered. Entity types are upper-cased.
    """
    if not raw:
        return []
    text = re.sub(r"```(?:json)?", "", raw).strip("`").strip()
    match = _JSON_RE.search(text)
    if not match:
        return []
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        try:
            cleaned = re.sub(r",\s*([}\]])", r"\1", match.group())
            data = json.loads(cleaned)
        except Exception:  # noqa: BLE001
            return []
    items = data.get("entities", []) if isinstance(data, dict) else []
    entities: List[Dict] = []
    for item in items:
        if isinstance(item, dict) and "text" in item and "type" in item:
            entities.append(
                {"text": str(item["text"]).strip(), "type": str(item["type"]).strip().upper()}
            )
    return entities


def run_experiment(
    client,
    eval_set: List[Dict],
    ckpt_dir: str,
    exp_name: str,
    mode: str,
    entity_types: List[str],
    few_shot: Optional[List[Dict]] = None,
    model_name: str = DEFAULT_MODEL,
    max_tokens: int = 1024,
    sleep: float = 0.3,
) -> List[Dict]:
    """Run one prompting configuration with resumable checkpoints.

    ``mode`` is ``"zero-shot"`` or ``"few-shot"``. Sentences already present in
    the checkpoint are skipped, so the function can be re-run after an
    interruption (e.g. a rate limit). Returns all rows sorted by index.
    """
    from tqdm import tqdm

    if mode not in ("zero-shot", "few-shot"):
        raise ValueError(f"Unknown mode: {mode!r}")
    if mode == "few-shot" and not few_shot:
        raise ValueError("few-shot mode requires demonstration examples")

    allowed: Set[str] = set(entity_types)
    existing = load_checkpoint(ckpt_dir, exp_name)
    done = {row["idx"] for row in existing}
    print(f"\n> {exp_name} ({mode}): {len(done)} / {len(eval_set)} already done")
    if len(done) == len(eval_set):
        print("  Complete - skipping.")
        return existing

    progress = tqdm(total=len(eval_set), initial=len(done), desc=exp_name)
    for idx, sample in enumerate(eval_set):
        if idx in done:
            continue
        text = " ".join(sample["tokens"])
        prompt = (
            build_zero_shot_prompt(text, entity_types)
            if mode == "zero-shot"
            else build_few_shot_prompt(text, entity_types, few_shot)
        )
        raw = call_llm(client, prompt, model_name=model_name, max_tokens=max_tokens)
        entities = parse_llm_output(raw)
        append_checkpoint(
            ckpt_dir,
            exp_name,
            {
                "idx": idx,
                "tokens": sample["tokens"],
                "true_tags": sample["tags"],
                "pred_tags": entities_to_bio(sample["tokens"], entities, allowed),
                "pred_entities": entities,
                "raw_output": raw,
            },
        )
        progress.update(1)
        time.sleep(sleep)  # gentle pacing between requests
    progress.close()
    return load_checkpoint(ckpt_dir, exp_name)
