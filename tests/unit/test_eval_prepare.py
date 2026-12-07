from eval.prepare_ragtruth import assign_dev, label_sentences, overlaps, prepare, split_passages


def test_split_passages_into_one_item_each():
    text = "passage 1:First one. More.\n\npassage 2:Second one.\n\npassage 3:Third."
    assert split_passages(text) == ["First one. More.", "Second one.", "Third."]


def test_split_passages_without_markers_keeps_the_text():
    assert split_passages("Just text.") == ["Just text."]


def test_overlap_rules():
    spans = [{"start": 10, "end": 20}]
    assert overlaps(0, 11, spans)  # touches the first character
    assert overlaps(15, 30, spans)
    assert not overlaps(0, 10, spans)  # end is exclusive
    assert not overlaps(20, 30, spans)
    assert not overlaps(0, 5, [])


def test_only_the_sentence_with_the_span_is_hallucinated():
    answer = "The shop opens at nine. It also sells moon rocks. Call us anytime."
    start = answer.index("moon")
    labelled = label_sentences(answer, [{"start": start, "end": start + 9}])
    flags = [s["hallucinated"] for s in labelled]
    assert flags == [False, True, False]
    assert labelled[1]["text"] == "It also sells moon rocks."
    assert answer[labelled[1]["start"] : labelled[1]["end"]] == labelled[1]["text"]


def test_dev_split_is_by_source_and_deterministic():
    ids = [str(i) for i in range(100)]
    dev = assign_dev(ids * 6)  # six answers per source must not be split across train and dev
    assert len(dev) == 15
    assert dev == assign_dev(ids)


def _resp(i, source, split, labels=()):
    return {
        "id": i,
        "source_id": source,
        "model": "m",
        "split": split,
        "quality": "good",
        "labels": list(labels),
        "response": "The shop opens at nine. It sells moon rocks.",
    }


def test_prepare_keeps_only_qa_and_the_official_test_split():
    sources = {
        "1": {
            "task_type": "QA",
            "source_info": {"question": "q", "passages": "passage 1:a\n\npassage 2:b"},
        },
        "2": {"task_type": "Summary", "source_info": "text"},
    }
    span = {"start": 24, "end": 44, "label_type": "Evident Baseless Info", "implicit_true": False}
    rows = prepare(
        [_resp("a", "1", "test", [span]), _resp("b", "2", "test"), _resp("c", "1", "test")], sources
    )
    assert [r["id"] for r in rows] == ["a", "c"]  # the Summary answer is gone
    assert all(r["split"] == "test" for r in rows)  # test is never moved into dev
    assert rows[0]["hallucinated"] and not rows[1]["hallucinated"]
    assert rows[0]["passages"] == ["a", "b"]
    assert [s["hallucinated"] for s in rows[0]["sentences"]] == [False, True]
