import pytest

from rag_eval.metrics import lexical as lx

GOLD = ["The Hub supports up to 64 paired devices at the same time."]


def test_context_scores_perfect_and_miss():
    assert lx.context_scores(GOLD, GOLD) == (1.0, 1.0)
    assert lx.context_scores(["Phone support is not offered."], GOLD) == (0.0, 0.0)


def test_context_scores_large_chunk_containing_gold_counts_as_hit():
    big = "Intro text about many other things. " + GOLD[0] + " More unrelated filler words here."
    p, r = lx.context_scores([big], GOLD)
    assert (p, r) == (1.0, 1.0)


def test_context_scores_small_chunk_inside_gold_counts_as_hit():
    p, r = lx.context_scores(["supports up to 64 paired devices"], GOLD)
    assert (p, r) == (1.0, 1.0)


def test_context_precision_penalises_distractors():
    p, r = lx.context_scores([GOLD[0], "Unrelated sentence about warranty claims."], GOLD)
    assert p == 0.5 and r == 1.0


def test_context_scores_none_without_gold_and_zero_precision_without_contexts():
    assert lx.context_scores(["x y z"], []) == (None, None)
    assert lx.context_scores([], GOLD) == (0.0, 0.0)


def test_faithfulness_supported_vs_unsupported():
    ctx = ["The Mini supports up to 16 paired devices at the same time."]
    ok = lx.check_claims("The Mini supports up to 16 paired devices.", ctx)
    bad = lx.check_claims("The Mini supports up to 16 paired devices. It has a camera.", ctx)
    assert lx.faithfulness(ok) == 1.0
    assert lx.faithfulness(bad) == 0.5 and bad[1].claim == "It has a camera."


def test_number_guard_catches_changed_figure():
    ctx = ["The Mini supports up to 16 paired devices at the same time."]
    swapped = lx.check_claims("The Mini supports up to 61 paired devices at the same time.", ctx)
    assert not swapped[0].supported


def test_known_weakness_negation_flip_is_not_detected():
    """Documented limitation: lexical overlap cannot see a dropped negation."""
    ctx = ["The Mini has no backup battery and switches off during a power cut."]
    flipped = lx.check_claims(
        "The Mini has a backup battery and switches off during a power cut.", ctx
    )
    assert flipped[0].supported  # a false negative of this metric, by design of the baseline


def test_faithfulness_none_for_abstention():
    checks = lx.check_claims("I don't have enough information to answer that.", ["anything"])
    assert checks == [] and lx.faithfulness(checks) is None


def test_abstention_detection():
    assert lx.is_abstention("Sorry, I do not know.")
    assert lx.is_abstention("There is no information about this.")
    assert not lx.is_abstention("The Hub supports 64 devices.")


def test_answer_relevance_reference_f1_and_fallback():
    assert (
        lx.answer_relevance(
            "q", "Hold the reset button 5 seconds", "Hold the reset button 5 seconds"
        )
        == 1.0
    )
    assert lx.answer_relevance("q", "totally different words", "hold reset button") == 0.0
    assert (
        lx.answer_relevance("Hub warranty length?", "The Hub warranty length is 24 months", None)
        == 1.0
    )
    assert lx.answer_relevance("Hub warranty length?", "Bananas are yellow", None) == 0.0


def test_citation_correctness_cases():
    ctxs = ["The Mini supports up to 16 paired devices.", "Phone support is not offered."]
    assert lx.citation_correctness("The Mini supports up to 16 paired devices. [1]", ctxs) == 1.0
    assert lx.citation_correctness("The Mini supports up to 16 paired devices. [2]", ctxs) == 0.0
    assert lx.citation_correctness("The Mini supports up to 16 paired devices. [7]", ctxs) == 0.0
    assert lx.citation_correctness("The Mini supports up to 16 paired devices. [1][2]", ctxs) == 0.5
    assert lx.citation_correctness("No citations here at all.", ctxs) is None


def test_factual_sentences_with_refusal_words_are_not_abstentions():
    assert not lx.is_abstention("Water damage is not covered by the warranty.")
    assert not lx.is_abstention("Phone support is not mentioned in the free plan, but chat is.")
    assert not lx.is_abstention("The Hub is not available in Canada.")
    assert not lx.is_abstention("Water damage is not covered. I don't know more.")  # not leading


@pytest.mark.parametrize(
    "text",
    [
        "I don't have enough information to answer that.",
        "Unfortunately, I cannot determine that from the documents.",
        "The provided context does not mention the price.",
        "This is not mentioned in the context.",
        "No, I do not know.",
        "I do not know. [1]",
    ],
)
def test_answer_level_refusals_are_abstentions(text):
    assert lx.is_abstention(text)


def test_lexical_check_covers_claim_sentences_that_look_like_refusals():
    ctx = ["Water damage is covered for 12 months."]
    checks = lx.check_claims("Water damage is not covered by the warranty.", ctx)
    assert len(checks) == 1  # previously skipped as an "abstention", so never checked
    assert not checks[0].supported or checks[0].claim.startswith("Water")
    assert lx.check_claims("I don't have enough information to answer that.", ctx) == []


def test_refusal_matching_is_linear_time():
    import time

    evil = "i " * 50_000 + "not mentioned " * 20_000
    t0 = time.perf_counter()
    lx.is_abstention(evil)
    lx.claims_of(evil)
    assert time.perf_counter() - t0 < 2.0


@pytest.mark.parametrize(
    "text",
    [
        "I'm sorry, but I can't find that.",
        "I cannot provide that.",
        "Based on the provided documents, I don't know.",
        "Thanks for asking. I don't know.",
        "**I don't know.**",
        "I don\u2019t know.",
    ],
)
def test_more_refusal_wordings(text):
    assert lx.is_abstention(text)
