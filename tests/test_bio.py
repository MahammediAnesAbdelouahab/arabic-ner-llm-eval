from arabic_ner_eval.bio import bio_to_entities, entities_to_bio


def test_bio_to_entities_basic():
    tokens = ["Ali", "Ben", "visited", "Oran"]
    tags = ["B-PERS", "I-PERS", "O", "B-GPE"]
    ents = bio_to_entities(tokens, tags)
    assert [(e["text"], e["type"], e["start"], e["end"]) for e in ents] == [
        ("Ali Ben", "PERS", 0, 2),
        ("Oran", "GPE", 3, 4),
    ]


def test_orphan_i_tag_opens_new_entity():
    ents = bio_to_entities(["a", "b"], ["I-ORG", "I-ORG"])
    assert [(e["text"], e["type"]) for e in ents] == [("a b", "ORG")]


def test_type_change_inside_span_splits_entity():
    ents = bio_to_entities(["a", "b"], ["B-ORG", "I-GPE"])
    assert [(e["text"], e["type"]) for e in ents] == [("a", "ORG"), ("b", "GPE")]


def test_roundtrip():
    tokens = ["x", "y", "z", "w"]
    tags = ["B-PERS", "I-PERS", "O", "B-LOC"]
    ents = bio_to_entities(tokens, tags)
    assert entities_to_bio(tokens, ents, {"PERS", "LOC"}) == tags


def test_longest_match_wins_and_no_overwrite():
    tokens = ["New", "York", "City", "York"]
    ents = [{"text": "York", "type": "LOC"}, {"text": "New York City", "type": "GPE"}]
    # The 3-word entity is placed first; the single "York" then lands on the free token.
    assert entities_to_bio(tokens, ents, {"LOC", "GPE"}) == ["B-GPE", "I-GPE", "I-GPE", "B-LOC"]


def test_disallowed_and_empty_entities_are_dropped():
    tokens = ["a", "b"]
    ents = [{"text": "a", "type": "ALIEN"}, {"text": "", "type": "PERS"}, {"text": "missing", "type": "PERS"}]
    assert entities_to_bio(tokens, ents, {"PERS"}) == ["O", "O"]


def test_type_is_normalised():
    assert entities_to_bio(["a"], [{"text": "a", "type": " pers "}], {"PERS"}) == ["B-PERS"]
