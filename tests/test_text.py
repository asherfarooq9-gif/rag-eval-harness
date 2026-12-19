from rag_eval.text import BM25, citation_indices, content_tokens, split_sentences, tokenize


def test_tokenize_keeps_numbers_and_stems_plurals():
    assert tokenize("The Hubs have 2.5 GHz, 64 devices") == [
        "the", "hub", "have", "2.5", "ghz", "64", "device"
    ]  # fmt: skip


def test_content_tokens_drop_stopwords():
    assert content_tokens("What is the warranty of the Hub?") == ["warranty", "hub"]


def test_split_sentences_keeps_citation_with_its_sentence():
    parts = split_sentences("The Mini supports 16 devices. [1] Next sentence here.")
    assert parts == ["The Mini supports 16 devices. [1]", "Next sentence here."]
    assert citation_indices(parts[0]) == [1]


def test_bm25_ranks_matching_doc_first_and_rare_terms_matter():
    docs = [content_tokens(t) for t in [
        "hub warranty is 24 months", "mini warranty is 12 months", "firmware updates monthly"
    ]]  # fmt: skip
    bm = BM25(docs)
    assert bm.top(content_tokens("hub warranty"), 1)[0][0] == 0
    assert bm.top(content_tokens("firmware"), 1)[0][0] == 2
    assert bm.scores(["zzz"]) == [0.0, 0.0, 0.0]
