# Can LLMs Replace Fine-tuned Models for Arabic NER?

[![tests](https://github.com/MahammediAnesAbdelouahab/arabic-ner-llm-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/MahammediAnesAbdelouahab/arabic-ner-llm-eval/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-ResearchGate-00CCBB)](https://www.researchgate.net/publication/417397886_Can_LLMs_Replace_Fine-tuned_Models_for_Arabic_NER_A_Zero-shot_and_Few-shot_Evaluation_on_Wojood)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MahammediAnesAbdelouahab/arabic-ner-llm-eval/blob/main/notebooks/colab_run.ipynb)

Code for the paper **"Can LLMs Replace Fine-tuned Models for Arabic NER? A Zero-shot and
Few-shot Evaluation on Wojood"**.

We evaluate **Llama 3.3 70B** (zero-shot and 3-shot prompting, served through the Groq API)
against the official **AraBERT-Wojood** fine-tuned baseline on the **Wojood** Arabic NER
corpus (21 flat entity types), using a 300-sentence stratified sample that over-represents
rare entity types.

## Headline results

Entity-level scores (exact span and type match, `seqeval`) on the 300-sentence sample, seed 42:

| System | Precision | Recall | F1 |
|--------|----------:|-------:|---:|
| AraBERT-Wojood (fine-tuned baseline) | 0.828 | 0.814 | **0.821** |
| Llama 3.3 70B, 3-shot | 0.477 | 0.382 | 0.424 |
| Llama 3.3 70B, zero-shot | 0.425 | 0.311 | 0.359 |

The best LLM configuration trails the fine-tuned baseline by 39.7 F1 points.
Numbers are also in [`results/reported/overall.csv`](results/reported/overall.csv).

## Repository layout

```text
.
├── src/arabic_ner_eval/     # library code (BIO utils, sampling, prompts, LLM runner, metrics, errors)
├── scripts/                 # the 4-step pipeline (see below)
├── notebooks/               # Google Colab runner
├── tests/                   # offline unit + end-to-end tests (fake LLM client)
├── docs/prompts.md          # English translation of the (Arabic) prompts
├── data/README.md           # how to obtain the Wojood predictions file
└── results/                 # reported headline numbers; generated outputs go to workdir/
```

## Quick start

```bash
git clone https://github.com/MahammediAnesAbdelouahab/arabic-ner-llm-eval.git
cd arabic-ner-llm-eval
pip install -r requirements.txt          # or: pip install -e .

# 1) Download the official Wojood predictions (gold tags + AraBERT-Wojood predictions)
mkdir -p workdir/data
wget -O workdir/data/sinalab_predictions.txt \
  "https://huggingface.co/SinaLab/ArabicWojood-FlatNER/resolve/main/predictions.txt"

# 2) Get a free API key from https://console.groq.com and export it
export GROQ_API_KEY="your-key-here"

# 3) Run the pipeline
python scripts/01_prepare_eval_set.py     # stratified sample, few-shot examples, baseline checkpoint
python scripts/02_run_llm.py              # zero-shot and few-shot runs (resumable)
python scripts/03_evaluate.py             # overall / per-type / rare-vs-common metrics + figure
python scripts/04_error_analysis.py       # missed / spurious / wrong-type breakdown
```

All intermediate and final files are written under `workdir/` (git-ignored).

| Step | Script | Main outputs (`workdir/...`) |
|------|--------|------------------------------|
| 1 | `01_prepare_eval_set.py` | `eval/eval_set_n300_seed42.json`, `eval/few_shot_seed42.json`, `eval/eval_indices_n300_seed42.json`, `checkpoints/arabert_wojood.jsonl` |
| 2 | `02_run_llm.py` | `checkpoints/llama-70b_zero.jsonl`, `checkpoints/llama-70b_few.jsonl` |
| 3 | `03_evaluate.py` | `results/metrics_overall.csv`, `metrics_per_type.csv`, `metrics_rare_vs_common.csv`, `f1_final.png` |
| 4 | `04_error_analysis.py` | `results/error_counts.csv`, `error_top_types.csv`, `error_confusions.csv` |

Step 2 writes one checkpoint line per sentence, so if you hit a rate limit or lose the
connection you can simply run the same command again and it resumes where it stopped.
Use `--mode zero` or `--mode few` to run a single configuration.

### Google Colab

Open [`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb). It mounts Google Drive (so the
checkpoints survive disconnections), reads the API key from Colab *Secrets*, and runs the
four steps.

### Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests are fully offline: they use a synthetic corpus and a fake LLM client, so no API key
or dataset download is needed.

## Method in brief

* **Data.** One source of truth: the official SinaLab `predictions.txt`, which contains the
  gold tags and the AraBERT-Wojood predictions for every token, so the baseline numbers are
  exactly those of the dataset authors.
* **Sampling.** 300 sentences: 70% drawn with probability proportional to a *rarity score*
  (maximum of `1 / #sentences containing the type`, over the types in the sentence), 30%
  drawn uniformly from the remaining sentences. Seed 42.
* **Prompts.** Arabic prompts with the list of entity types and strict JSON-only output
  instructions; the few-shot variant adds three demonstrations taken from outside the sample
  (see [`docs/prompts.md`](docs/prompts.md)).
* **Decoding.** `llama-3.3-70b-versatile`, temperature 0, `max_tokens` 1024.
* **Alignment.** The JSON answer is parsed and every predicted entity is projected back onto
  the tokens by greedy longest-first surface matching; types outside the 21-type set are
  discarded.
* **Metrics.** Entity-level precision / recall / F1 with `seqeval` (exact span + exact type).

## Notes on the experimental setup

* **Entity descriptions.** The Wojood types `OCC` (occupation) and `CURR` (currency) have no
  description in the prompt dictionary, so the model sees them as a bare name (`- OCC: OCC`).
  The reported experiments were run this way, and `02_run_llm.py` prints a warning listing
  such types. Keep this in mind when reading the per-type results for these two types.
* **Rare vs. common types.** A type is *rare* if it has fewer than 20 gold-tagged **tokens**
  (`B-` and `I-` tags) in the 300-sentence sample; `--rare-threshold` changes the cut-off.
* **Reproducibility.** Sampling is deterministic for a given predictions file and seed
  (the evaluation indices are saved in `eval_indices_*.json`). LLM outputs can still vary
  slightly over time, because hosted models and serving stacks change even at temperature 0.
* **Data licence.** The corpus is not redistributed here; follow the terms of the Wojood
  authors (see `data/README.md`).

<!-- PAPER-INFO:START -->
## Paper

> **Can LLMs Replace Fine-tuned Models for Arabic NER? A Zero-shot and Few-shot Evaluation on Wojood**  
> Anes Abdelouahab Mahammedi, Abdelghani Bouziane, Yasser Yahiaoui, Djelloul Bouchiha

- **Paper:** [ResearchGate](https://www.researchgate.net/publication/417397886_Can_LLMs_Replace_Fine-tuned_Models_for_Arabic_NER_A_Zero-shot_and_Few-shot_Evaluation_on_Wojood)
- **Book chapter:** to appear (chapter number will be added after publication).

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{mahammedi2026arabicner,
  title        = {{Can LLMs Replace Fine-tuned Models for Arabic NER? A Zero-shot and Few-shot Evaluation on Wojood}},
  author       = {Mahammedi, Anes Abdelouahab and Bouziane, Abdelghani and Yahiaoui, Yasser and Bouchiha, Djelloul},
  year         = {2026},
  howpublished = {\url{https://www.researchgate.net/publication/417397886_Can_LLMs_Replace_Fine-tuned_Models_for_Arabic_NER_A_Zero-shot_and_Few-shot_Evaluation_on_Wojood}},
  note         = {Book chapter, to appear}
}
```

and the Wojood corpus:

```bibtex
@inproceedings{jarrar-etal-2022-wojood,
  title     = {Wojood: Nested {A}rabic Named Entity Corpus and Recognition using {BERT}},
  author    = {Jarrar, Mustafa and Khalilia, Mohammed and Ghanem, Sana},
  booktitle = {Proceedings of the Thirteenth Language Resources and Evaluation Conference},
  pages     = {3626--3636},
  year      = {2022},
  address   = {Marseille, France},
  publisher = {European Language Resources Association},
  url       = {https://aclanthology.org/2022.lrec-1.387/}
}
```

Repository metadata is in [`CITATION.cff`](CITATION.cff); GitHub's **Cite this repository** button uses it.
<!-- PAPER-INFO:END -->

## Authors

Anes Abdelouahab Mahammedi, Abdelghani Bouziane, Yasser Yahiaoui, Djelloul Bouchiha -
Department of Computer Science, Faculty of Science, University of Naama, EEDIS Lab., Algeria.

## License

[MIT](LICENSE)
