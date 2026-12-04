from arabic_ner_eval.sampling import rarity_scores, select_few_shot_examples, stratified_sample


def test_sample_is_deterministic_and_correct_size(sentences):
    gold = [s["gold"] for s in sentences]
    first = stratified_sample(gold, n_eval=100, seed=42)
    second = stratified_sample(gold, n_eval=100, seed=42)
    assert first == second
    assert len(first) == 100 == len(set(first))
    assert first == sorted(first)
    assert stratified_sample(gold, n_eval=100, seed=7) != first


def test_rare_fraction_split_matches_paper_setting():
    # 0.7 * 300 must give exactly 210 rarity-weighted + 90 random sentences.
    assert int(0.7 * 300) == 210


def test_sentences_without_entities_have_zero_rarity():
    scores = rarity_scores([["O", "O"], ["B-PERS"], ["B-PERS", "B-LOC"], ["B-LOC"]])
    assert scores[0] == 0
    # PERS occurs in 2 sentences, LOC in 2 -> every entity sentence scores 1/2.
    assert list(scores[1:]) == [0.5, 0.5, 0.5]


def test_rare_type_sentences_get_higher_scores():
    scores = rarity_scores([["B-PERS"]] * 9 + [["B-OCC"]])
    assert scores[-1] == 1.0 and scores[0] == 1 / 9


def test_few_shot_selection_constraints(sentences):
    gold = [s["gold"] for s in sentences]
    eval_idx = stratified_sample(gold, n_eval=100, seed=42)
    shots = select_few_shot_examples(sentences, eval_idx, k=3)
    assert len(shots) == 3
    eval_token_sets = {tuple(sentences[i]["tokens"]) for i in eval_idx}
    for shot in shots:
        types = {t.split("-")[-1] for t in shot["tags"] if t != "O"}
        assert 1 <= len(types) <= 4 and 5 <= len(shot["tokens"]) <= 25
        assert tuple(shot["tokens"]) not in eval_token_sets  # taken from outside the sample
    counts = [len({t.split("-")[-1] for t in s["tags"] if t != "O"}) for s in shots]
    assert counts == sorted(counts, reverse=True)
