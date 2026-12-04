# Prompts

The prompts used in the experiments are written **in Arabic**, to match the language of the
input sentences. The exact Arabic strings live in
[`src/arabic_ner_eval/prompts.py`](../src/arabic_ner_eval/prompts.py). This page gives an
English translation for readers who do not read Arabic. Do not edit the Arabic text if you
want to reproduce the reported numbers.

Placeholders: `{types}` is the list of allowed entity types (one `- TYPE: description` line
per type), `{text}` is the input sentence (tokens joined by spaces).

## Zero-shot prompt

```text
You are an expert in extracting named entities (NER) from Arabic texts.

Extract all named entities from the text and classify them by type.

Allowed entity types:
{types}

Strict instructions:
1. Return JSON only, with no additional explanation.
2. "text" must be the entity text exactly as it appears.
3. "type" must be one of the types above only.
4. If there are no entities, return: {"entities": []}.

Format:
{"entities": [{"text": "...", "type": "..."}]}

Text:
{text}

JSON:
```

## Few-shot prompt (3 demonstrations)

```text
You are an expert in extracting named entities (NER) from Arabic texts.

Allowed entity types:
{types}

Instructions: return JSON only, in the same format as the examples. Do not add any explanation.

Example 1:
Text: {example sentence}
Answer: {"entities": [{"text": "...", "type": "..."}, ...]}

Example 2:
...
Example 3:
...

Now apply the same method:
Text: {text}
Answer:
```

The demonstrations are selected by `select_few_shot_examples` from sentences that are *not*
in the evaluation sample: candidates have 1-4 distinct entity types and 5-25 tokens, and
the three with the most distinct types are used.

## Entity-type descriptions (English translation)

| Type | Description shown to the model (translated) |
|------|---------------------------------------------|
| PERS | person - names of people |
| LOC | geographic place - cities, countries, regions |
| GPE | geopolitical entity - countries and cities as political units |
| ORG | organization - companies, institutions, parties |
| DATE | date - dates, days, months, years |
| TIME | time - times of day |
| EVENT | named event - conferences, wars, tournaments |
| PRODUCT | product or brand |
| CARDINAL | cardinal number |
| ORDINAL | ordinal number |
| PERCENT | percentage |
| MONEY | monetary amount with currency |
| QUANTITY | quantity with a unit of measurement |
| NORP | nationality / religion / political group |
| FAC | facility - buildings, airports, roads |
| LANGUAGE | language |
| LAW | law or legal document |
| UNIT | unit of measurement |
| WEBSITE | website |
| OCC | *(no description - the bare name `OCC` is shown)* |
| CURR | *(no description - the bare name `CURR` is shown)* |

`PERSON` and `WORK_OF_ART` also exist in the dictionary but are not Wojood tags and are
never shown to the model.

> **Note on `OCC` and `CURR`.** These two Wojood types have no entry in the description
> dictionary, so in the reported experiments they appear in the prompt as `- OCC: OCC` and
> `- CURR: CURR`. This matters when interpreting the per-type results for these types.
