from arabic_ner_eval.llm import parse_llm_output


def test_plain_json():
    raw = '{"entities": [{"text": "Oran", "type": "gpe"}]}'
    assert parse_llm_output(raw) == [{"text": "Oran", "type": "GPE"}]


def test_markdown_fenced_json():
    raw = '```json\n{"entities": [{"text": "Ali", "type": "PERS"}]}\n```'
    assert parse_llm_output(raw) == [{"text": "Ali", "type": "PERS"}]


def test_json_with_surrounding_prose_and_trailing_comma():
    raw = 'Here you go: {"entities": [{"text": "Ali", "type": "PERS"},]} Hope it helps!'
    assert parse_llm_output(raw) == [{"text": "Ali", "type": "PERS"}]


def test_invalid_inputs_return_empty_list():
    for raw in (None, "", "no json here", "{broken", '{"entities": "oops"}', "[1, 2]"):
        assert parse_llm_output(raw) == []


def test_items_missing_keys_are_skipped():
    raw = '{"entities": [{"text": "a"}, {"type": "ORG"}, {"text": "b", "type": "ORG"}, 5]}'
    assert parse_llm_output(raw) == [{"text": "b", "type": "ORG"}]
