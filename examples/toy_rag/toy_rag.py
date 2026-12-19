"""A deliberately small BM25-only RAG used as the demo system under test.

Retrieval: sentence-aware chunks (up to ``chunk_words`` words) ranked with BM25.
Generation: no LLM. It extracts the best-matching sentence from the retrieved chunks and cites
it as ``[n]``; it abstains when the best chunk covers too few question terms. This keeps the
whole demo offline and deterministic, and makes the effect of chunk size easy to explain.
"""

from __future__ import annotations

from pathlib import Path

from rag_eval.text import BM25, content_tokens, split_sentences, tokenize

CORPUS_DIR = Path(__file__).parent / "corpus"
ABSTAIN_TEXT = "I don't have enough information to answer that."
MIN_QUESTION_COVERAGE = 0.5  # IDF-weighted; fixed by reasoning, NOT tuned on the eval dataset


def chunk_text(text: str, chunk_words: int) -> list[str]:
    """Pack whole sentences into chunks of at most ``chunk_words`` words (min one sentence)."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for sent in split_sentences(text):
        n = len(sent.split())
        if current and size + n > chunk_words:
            chunks.append(" ".join(current))
            current, size = [], 0
        current.append(sent)
        size += n
    if current:
        chunks.append(" ".join(current))
    return chunks


class ToyRag:
    def __init__(self, chunk_words: int, top_k: int = 3, corpus_dir: Path = CORPUS_DIR) -> None:
        self.top_k = top_k
        self.chunks: list[str] = []
        for path in sorted(corpus_dir.glob("*.txt")):
            self.chunks += chunk_text(path.read_text(encoding="utf-8"), chunk_words)
        self._chunk_index = BM25([content_tokens(c) for c in self.chunks])
        sentences = [s for c in self.chunks for s in split_sentences(c)]
        self._sent_index = BM25([content_tokens(s) for s in sentences])
        self._sent_pos = {s: i for i, s in enumerate(sentences)}

    def _weighted_coverage(self, query: list[str], chunk: str) -> float:
        """IDF-weighted share of question terms found in ``chunk``.

        Plain coverage let 'Does the Hub support Matter?' match a support-policy chunk on the
        common words 'aurora' and 'support'. Weighting by IDF makes the unmatched rare term
        ('matter') count for more. Terms unseen in the corpus get the maximum IDF.
        """
        idf = self._chunk_index.idf
        top = max(idf.values())
        present = set(tokenize(chunk))
        weights = [(idf.get(t, top), t in present) for t in query]
        total = sum(w for w, _ in weights)
        return sum(w for w, hit in weights if hit) / total if total else 0.0

    def answer(self, question: str) -> dict[str, object]:
        q = content_tokens(question)
        hits = [i for i, s in self._chunk_index.top(q, self.top_k) if s > 0]
        contexts = [self.chunks[i] for i in hits]
        if not contexts or self._weighted_coverage(q, contexts[0]) < MIN_QUESTION_COVERAGE:
            return {"answer": ABSTAIN_TEXT, "contexts": contexts}
        scores = self._sent_index.scores(q)  # once per question, not once per sentence
        best_score, best_sentence, best_ctx = -1.0, "", 0
        for n, ctx in enumerate(contexts, start=1):
            for sent in split_sentences(ctx):
                score = scores[self._sent_pos[sent]]
                if score > best_score:
                    best_score, best_sentence, best_ctx = score, sent, n
        return {"answer": f"{best_sentence} [{best_ctx}]", "contexts": contexts}


_INSTANCES: dict[int, ToyRag] = {}


def _get(chunk_words: int) -> ToyRag:
    if chunk_words not in _INSTANCES:
        _INSTANCES[chunk_words] = ToyRag(chunk_words)
    return _INSTANCES[chunk_words]


def small_chunks(question: str) -> dict[str, object]:
    """Callable adapter target: ~30-word chunks (about one sentence each)."""
    return _get(30).answer(question)


def large_chunks(question: str) -> dict[str, object]:
    """Callable adapter target: ~120-word chunks (about a whole document each)."""
    return _get(120).answer(question)
