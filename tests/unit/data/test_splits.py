from rebooklab.data.splits import OpeningIndex, jaccard


def test_opening_index_finds_the_nearest_training_text() -> None:
    index = OpeningIndex()
    index.add("near", "we need to be in Marlowe by six and can add forty pounds")
    index.add("far", "please find anything leaving after lunch for the three of us")
    text = "we need to be in Marlowe by six and can add fifty pounds"
    score, owner = index.closest(text)
    assert owner == "near"
    assert score == jaccard(text, "we need to be in Marlowe by six and can add forty pounds")
    assert 0.5 < score < 1
    assert index.closest("nothing in common here at all today") == (0.0, "")


def test_short_texts_compare_as_a_whole() -> None:
    assert jaccard("Yes please", "yes, please") == 1
    assert jaccard("Yes please", "No thanks") == 0
