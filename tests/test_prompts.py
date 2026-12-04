from arabic_ner_eval.prompts import (
    ENTITY_DESCRIPTIONS,
    build_few_shot_prompt,
    build_zero_shot_prompt,
    missing_descriptions,
)


def test_zero_shot_prompt_contains_types_input_and_json_format():
    prompt = build_zero_shot_prompt("INPUT-TEXT", ["PERS", "GPE"])
    assert "- PERS: " + ENTITY_DESCRIPTIONS["PERS"] in prompt
    assert "INPUT-TEXT" in prompt and '{"entities": [' in prompt
    assert prompt.rstrip().endswith("JSON:")


def test_few_shot_prompt_embeds_examples_as_json():
    examples = [{"tokens": ["Ali", "went"], "tags": ["B-PERS", "O"]}]
    prompt = build_few_shot_prompt("INPUT-TEXT", ["PERS"], examples)
    assert '"text": "Ali", "type": "PERS"' in prompt
    assert "INPUT-TEXT" in prompt
    assert prompt.rstrip().endswith("الإجابة:")


def test_known_gap_types_without_description():
    # Documented behaviour of the reported experiments (see prompts.py docstring).
    assert missing_descriptions(["PERS", "OCC", "CURR", "UNIT"]) == ["CURR", "OCC"]
    assert "- OCC: OCC" in build_zero_shot_prompt("x", ["OCC"])
