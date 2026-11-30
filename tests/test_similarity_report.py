from eval.similarity_report import describe, top_similarities, verdict


class FakeRetriever:
    def __init__(self, sims_by_question):
        self.sims_by_question = sims_by_question

    def semantic_scores(self, question):
        return self.sims_by_question[question]


QUESTIONS = [
    {"id": "q1", "question": "answerable one", "should_refuse": False},
    {"id": "q2", "question": "answerable two", "should_refuse": False},
    {"id": "q3", "question": "not in docs", "should_refuse": True},
]


def test_top_similarity_is_the_best_chunk_per_question_and_split_by_type():
    retriever = FakeRetriever({
        "answerable one": [0.1, 0.8, 0.3],
        "answerable two": [0.6, 0.2],
        "not in docs": [0.3, 0.25],
    })

    groups = top_similarities(retriever, QUESTIONS)

    assert groups["answerable"] == [("q1", 0.8), ("q2", 0.6)]
    assert groups["refuse"] == [("q3", 0.3)]


def test_describe_reports_min_median_max():
    d = describe([("a", 0.2), ("b", 0.6), ("c", 0.4)])
    assert (d["n"], d["min"], d["median"], d["max"]) == (3, 0.2, 0.4, 0.6)


def test_verdict_reports_a_clean_gap():
    groups = {"answerable": [("q1", 0.8), ("q2", 0.6)], "refuse": [("q3", 0.3)]}
    text = verdict(groups)
    assert "Clean gap" in text and "0.30" in text and "0.60" in text


def test_verdict_reports_overlap():
    groups = {"answerable": [("q1", 0.8), ("q2", 0.4)], "refuse": [("q3", 0.5)]}
    assert "Overlap" in verdict(groups)


def test_verdict_needs_both_groups():
    assert "Need both" in verdict({"answerable": [("q1", 0.8)], "refuse": []})
