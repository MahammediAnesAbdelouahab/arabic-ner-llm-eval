# Data

The Wojood corpus is **not redistributed** in this repository. Download the official
prediction file published by SinaLab and respect the licence terms of the corpus.

```bash
mkdir -p workdir/data
wget -O workdir/data/sinalab_predictions.txt \
  "https://huggingface.co/SinaLab/ArabicWojood-FlatNER/resolve/main/predictions.txt"
```

Source: <https://huggingface.co/SinaLab/ArabicWojood-FlatNER>

## File format

Tab-separated, one token per line, blank line between sentences, with a header row:

```text
Token<TAB>Gold<TAB>Prediction
...
```

* `Gold` - gold flat-NER tag in BIO format (21 Wojood entity types).
* `Prediction` - tag predicted by the official fine-tuned AraBERT-Wojood model.

Using this single file as the source of both the gold labels and the baseline predictions
guarantees that the baseline numbers are exactly the ones released by the dataset authors.
At the time of writing the file contains 5,990 sentences.
