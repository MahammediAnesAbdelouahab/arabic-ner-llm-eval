"""Prompt templates (Arabic) used for the zero-shot and few-shot configurations.

The prompts are written in Arabic to match the language of the input text. The
Arabic strings below are the *exact* prompts used in the experiments; an English
translation is provided in ``docs/prompts.md``. Do not edit the Arabic text if
you want to reproduce the reported numbers.

NOTE: ``ENTITY_DESCRIPTIONS`` has no entry for the Wojood types ``OCC``
(occupation) and ``CURR`` (currency). In the reported experiments those two
types therefore appear in the prompt as a bare name (e.g. ``- OCC: OCC``).
``missing_descriptions`` lists such types so the situation is explicit.
"""

import json
from typing import Iterable, List

from .bio import bio_to_entities

# Arabic one-line description of each entity type (English gloss in comments).
ENTITY_DESCRIPTIONS = {
    'PERS': 'شخص — أسماء الأشخاص',  # person
    'PERSON': 'شخص — أسماء الأشخاص',  # person (alias, unused by Wojood tags)
    'LOC':  'مكان جغرافي — مدن، دول، مناطق',  # location
    'GPE':  'كيان جيوسياسي — دول ومدن كوحدات سياسية',  # geopolitical entity
    'ORG':  'منظمة — شركات، مؤسسات، أحزاب',  # organization
    'DATE': 'تاريخ — تواريخ وأيام وأشهر وسنوات',  # date
    'TIME': 'وقت — أوقات اليوم',  # time
    'EVENT': 'حدث مسمى — مؤتمرات، حروب، بطولات',  # event
    'PRODUCT': 'منتج أو علامة تجارية',  # product
    'CARDINAL': 'عدد كمي',  # cardinal number
    'ORDINAL': 'عدد ترتيبي',  # ordinal number
    'PERCENT': 'نسبة مئوية',  # percentage
    'MONEY': 'مبلغ مالي مع العملة',  # monetary amount
    'QUANTITY': 'كمية مع وحدة قياس',  # quantity
    'NORP': 'جنسية / ديانة / مجموعة سياسية',  # nationality / religious / political group
    'FAC': 'منشأة — مبانٍ، مطارات، طرق',  # facility
    'LANGUAGE': 'لغة',  # language
    'LAW': 'قانون أو وثيقة قانونية',  # law
    'WORK_OF_ART': 'عمل فني — كتاب، فيلم، أغنية',  # work of art (unused by Wojood tags)
    'UNIT': 'وحدة قياس',  # unit of measurement
    'WEBSITE': 'موقع ويب',  # website
}

def _block(types):
    """Render the allowed-types list: one ``- TYPE: description`` line per type.

    Types without an entry in ``ENTITY_DESCRIPTIONS`` fall back to their bare name.
    """
    return '\n'.join(f"- {t}: {ENTITY_DESCRIPTIONS.get(t, t)}" for t in types)

def build_zero_shot_prompt(text, types):
    """Zero-shot prompt: task, allowed types, strict JSON-only instructions, then the input."""
    return f"""أنت خبير في استخراج الكيانات المسماة (NER) من النصوص العربية.

استخرج جميع الكيانات المسماة من النص وصنّفها حسب النوع.

أنواع الكيانات المسموح بها:
{_block(types)}

تعليمات صارمة:
1. أعد JSON فقط، بدون أي شرح إضافي.
2. "text" يجب أن يكون نص الكيان كما يظهر تماماً.
3. "type" يجب أن يكون أحد الأنواع أعلاه فقط.
4. إذا لم توجد كيانات أعد: {{"entities": []}}.

الصيغة:
{{"entities": [{{"text": "...", "type": "..."}}]}}

النص:
{text}

JSON:"""


def build_few_shot_prompt(text, types, examples):
    """Few-shot prompt: allowed types, short instruction, worked examples, then the input."""
    ex_str = ""
    for i, ex in enumerate(examples, 1):
        ex_text = ' '.join(ex['tokens'])
        ex_ents = [{'text': e['text'], 'type': e['type']}
                   for e in bio_to_entities(ex['tokens'], ex['tags'])]
        ex_json = json.dumps({"entities": ex_ents}, ensure_ascii=False)
        ex_str += f"\nمثال {i}:\nالنص: {ex_text}\nالإجابة: {ex_json}\n"
    return f"""أنت خبير في استخراج الكيانات المسماة (NER) من النصوص العربية.

أنواع الكيانات المسموح بها:
{_block(types)}

تعليمات: أعد JSON فقط بنفس صيغة الأمثلة. لا تضف شرحاً.
{ex_str}
الآن طبّق نفس المنهج:
النص: {text}
الإجابة:"""


def missing_descriptions(types: Iterable[str]) -> List[str]:
    """Entity types that have no entry in ``ENTITY_DESCRIPTIONS``."""
    return sorted(t for t in types if t not in ENTITY_DESCRIPTIONS)
