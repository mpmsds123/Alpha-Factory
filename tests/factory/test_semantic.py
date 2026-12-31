from pathlib import Path

from alpha_orchestrator.factory import semantic

DOCS = {
    1: "Stocks bought by insiders such as executives earn higher returns.",
    2: "Analyst forecast revisions drift for a month.",
    3: "Low volatility stocks beat high volatility stocks.",
}


def test_words_find_the_claim_about_the_same_thing() -> None:
    got = semantic.Matcher().scores("Mean value of shares bought by executives", DOCS)
    assert semantic.Matcher().method == "words"
    assert max(got, key=lambda k: got[k]) == 1 and got[3] == 0.0


def test_a_model_is_asked_once_per_document(tmp_path: Path) -> None:
    asked: list[str] = []

    def embed(texts):  # type: ignore[no-untyped-def]
        asked.extend(texts)
        return [[float("insider" in t), float("Analyst" in t), 1.0] for t in texts]

    cache = str(tmp_path / "v" / "vectors.json")
    first = semantic.Matcher("m", cache, embed)
    got = first.scores("insider trades", DOCS)
    assert max(got, key=lambda k: got[k]) == 1 and len(asked) == 4
    semantic.Matcher("m", cache, embed).scores("insider trades", DOCS)
    assert len(asked) == 5  # only the new question; the documents come from the file


def test_a_missing_model_falls_back_to_words() -> None:
    assert semantic.local_model("no/such-model") is None
    assert semantic.cosine([0.0], [1.0]) == 0.0
