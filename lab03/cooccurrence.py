"""Pure-NumPy Word-Context Co-occurrence Matrix & Cosine Similarity.

Implements vocabulary construction, symmetric context-window co-occurrence counting,
matrix sparsity measurement, cosine similarity, and nearest-neighbor retrieval
without using Word2Vec, gensim, or scikit-learn.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from typing import Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

# Basic English stopwords for optional filtering in co-occurrence & semantic search
DEFAULT_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "br", "but", "by", "can", "could", "d", "did", "do", "does",
    "doing", "down", "during", "each", "few", "for", "from", "further", "had",
    "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself",
    "just", "ll", "m", "me", "more", "most", "my", "myself", "no", "nor", "not",
    "now", "o", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
    "ourselves", "out", "over", "own", "re", "s", "same", "she", "should", "so",
    "some", "such", "t", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "ve", "very", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "would", "y", "you", "your", "yours", "yourself", "yourselves",
    "one", "two", "also", "even", "much", "many", "well", "still", "get", "got",
    "really", "actually", "make", "made", "see", "seen", "like", "just",
}

_HTML_BR_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z]+")


def tokenize_text(
    text: str,
    stopwords: Optional[Set[str]] = None,
    min_token_len: int = 1,
) -> List[str]:
    """Normalize text and extract lowercase alphabetic tokens."""
    cleaned = _HTML_BR_RE.sub(" ", text.lower())
    tokens = _TOKEN_RE.findall(cleaned)
    if min_token_len > 1:
        tokens = [t for t in tokens if len(t) >= min_token_len]
    if stopwords is not None:
        tokens = [t for t in tokens if t not in stopwords]
    return tokens


def build_vocabulary(
    corpus: Sequence[Union[str, Sequence[str]]],
    min_count: int = 1,
    max_vocab: Optional[int] = None,
    stopwords: Optional[Set[str]] = None,
    min_token_len: int = 1,
) -> Tuple[dict, dict, int, List[List[str]]]:
    """Build deterministic vocabulary mappings and tokenized corpus.

    Args:
        corpus: Sequence of raw documents (str) or pre-tokenized documents (list[str]).
        min_count: Minimum document-wide token frequency to keep in vocabulary.
        max_vocab: Optional cap keeping only the top-`max_vocab` most frequent tokens.
        stopwords: Optional set of tokens to exclude.
        min_token_len: Minimum character length for tokens.

    Returns:
        word2id, id2word, vocab_size, tokenized_corpus
    """
    tokenized_corpus: List[List[str]] = []
    counts: Counter = Counter()

    for doc in corpus:
        if isinstance(doc, str):
            tokens = tokenize_text(doc, stopwords=stopwords, min_token_len=min_token_len)
        else:
            tokens = [str(t).lower() for t in doc]
            if min_token_len > 1:
                tokens = [t for t in tokens if len(t) >= min_token_len]
            if stopwords is not None:
                tokens = [t for t in tokens if t not in stopwords]
        tokenized_corpus.append(tokens)
        counts.update(tokens)

    # Filter by minimum frequency
    filtered = [(word, freq) for word, freq in counts.items() if freq >= min_count]

    # Optionally truncate to top max_vocab by frequency (tie-break alphabetically)
    if max_vocab is not None and len(filtered) > max_vocab:
        filtered.sort(key=lambda item: (-item[1], item[0]))
        filtered = filtered[:max_vocab]

    # Deterministic alphabetical ordering for index mapping
    vocab = sorted(word for word, _ in filtered)
    vocab_size = len(vocab)
    word2id = {word: idx for idx, word in enumerate(vocab)}
    id2word = {idx: word for idx, word in enumerate(vocab)}

    return word2id, id2word, vocab_size, tokenized_corpus


def build_cooccurrence_matrix(
    tokenized_corpus: Sequence[Sequence[str]],
    word2id: dict,
    vocab_size: int,
    window_size: int = 2,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Build symmetric word-context co-occurrence matrix of shape (vocab_size, vocab_size).

    Uses pure NumPy indexing while preserving true token distances even when
    out-of-vocabulary tokens appear inside the window.
    """
    if window_size < 1:
        raise ValueError("window_size must be >= 1")

    matrix = np.zeros((vocab_size, vocab_size), dtype=dtype)

    for tokens in tokenized_corpus:
        length = len(tokens)
        if length < 2:
            continue

        ids = np.fromiter(
            (word2id.get(tok, -1) for tok in tokens),
            dtype=np.int32,
            count=length,
        )

        max_offset = min(window_size, length - 1)
        for offset in range(1, max_offset + 1):
            left = ids[:-offset]
            right = ids[offset:]
            valid = (left >= 0) & (right >= 0)
            if np.any(valid):
                l_idx = left[valid]
                r_idx = right[valid]
                np.add.at(matrix, (l_idx, r_idx), 1.0)
                np.add.at(matrix, (r_idx, l_idx), 1.0)

    return matrix


def compute_sparsity(matrix: np.ndarray) -> Tuple[int, int, float]:
    """Return (non_zero_count, total_elements, sparsity_ratio)."""
    total = int(matrix.size)
    non_zero = int(np.count_nonzero(matrix))
    if total == 0:
        return 0, 0, 0.0
    sparsity = 1.0 - (non_zero / total)
    return non_zero, total, float(sparsity)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D NumPy vectors (returns 0.0 if norm == 0)."""
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def most_similar(
    word: str,
    matrix: np.ndarray,
    word2id: dict,
    id2word: dict,
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    """Return top_k nearest neighbors by cosine similarity. Returns [] for OOV words."""
    if word not in word2id or top_k <= 0 or matrix.shape[0] <= 1:
        return []

    target_id = word2id[word]
    target_vec = np.asarray(matrix[target_id], dtype=np.float64)
    target_norm = float(np.linalg.norm(target_vec))

    if target_norm == 0.0:
        return []

    mat = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(mat, axis=1)
    dots = mat @ target_vec

    denom = norms * target_norm
    sims = np.zeros(mat.shape[0], dtype=np.float64)
    nonzero_mask = denom > 0.0
    sims[nonzero_mask] = dots[nonzero_mask] / denom[nonzero_mask]
    sims[target_id] = -np.inf  # Exclude query word itself

    k = min(top_k, mat.shape[0] - 1)
    # Deterministic descending sort by similarity, tie-break alphabetically
    order = sorted(
        (idx for idx in range(mat.shape[0]) if idx != target_id),
        key=lambda idx: (-sims[idx], id2word[idx]),
    )[:k]

    return [(id2word[idx], float(sims[idx])) for idx in order]


def export_similarity_csv(
    rows: Iterable[Tuple[str, float]],
    output_path: str = "results.csv",
) -> None:
    """Export similarity results to CSV (default: results.csv)."""
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Similar_Word", "Cosine_Similarity"])
        for word, sim in rows:
            writer.writerow([word, f"{sim:.6f}"])


def run_smoke_tests() -> None:
    """Run built-in unit/smoke tests for pure-NumPy co-occurrence implementation."""
    # 1. Verify no Word2Vec / gensim / sklearn dependencies in this module
    for _name, _obj in globals().items():
        _mod = getattr(_obj, "__module__", "") or ""
        assert not _mod.startswith(("gensim", "sklearn")), (
            f"Core cooccurrence.py must not depend on {_mod}"
        )
    assert "Word2Vec" not in globals(), "cooccurrence.py must not use Word2Vec"
    if __name__ == "__main__":
        assert "gensim" not in sys.modules and "sklearn" not in sys.modules, (
            "Standalone cooccurrence.py must not import gensim or sklearn"
        )

    # 2. Toy corpus vocabulary & symmetric matrix check
    toy_corpus = [
        "the doctor treats the patient",
        "the physician treats the patient",
        "the doctor works in the hospital",
        "the physician works in the clinic",
        "the cat eats the fish",
        "the dog eats the meat",
    ]
    w2i, i2w, v_size, tok_corpus = build_vocabulary(toy_corpus, min_count=1)
    assert v_size == len(w2i) == len(i2w) and v_size > 0

    X = build_cooccurrence_matrix(tok_corpus, w2i, v_size, window_size=2)
    assert X.shape == (v_size, v_size), "Matrix shape mismatch"
    assert np.allclose(X, X.T), "Co-occurrence matrix must be symmetric"
    assert np.all(X >= 0), "Co-occurrence counts must be non-negative"

    non_zero, total, sparsity = compute_sparsity(X)
    assert total == v_size * v_size
    assert 0.0 <= sparsity <= 1.0

    # 3. Cosine similarity invariants
    doc_vec = X[w2i["doctor"]]
    assert abs(cosine_similarity(doc_vec, doc_vec) - 1.0) < 1e-6, "Self similarity must be 1.0"
    assert cosine_similarity(doc_vec, np.zeros_like(doc_vec)) == 0.0, "Zero vector must return 0.0"
    assert cosine_similarity(np.zeros(5), np.zeros(5)) == 0.0, "Zero-zero must return 0.0"
    assert abs(cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0]))) < 1e-9

    # 4. most_similar accuracy, self-exclusion, consistency, and OOV handling
    neighbors = most_similar("doctor", X, w2i, i2w, top_k=5)
    assert len(neighbors) == 5
    assert all(w != "doctor" for w, _ in neighbors), "most_similar must exclude query word"
    assert neighbors[0][0] == "physician", f"Expected 'physician' top-1, got {neighbors[0]}"
    for w, s in neighbors:
        direct = cosine_similarity(X[w2i["doctor"]], X[w2i[w]])
        assert abs(s - direct) < 1e-6, f"Mismatch between most_similar and cosine_similarity for {w}"

    oov_res = most_similar("nonexistent_oov_token", X, w2i, i2w, top_k=5)
    assert oov_res == [], f"Expected [] for OOV word, got {oov_res}"

    # 5. min_count, max_vocab, and stopwords filtering checks
    w2i_sw, _, v_sw, _ = build_vocabulary(
        toy_corpus, min_count=2, max_vocab=5, stopwords=DEFAULT_STOPWORDS
    )
    assert "the" not in w2i_sw, "Stopword 'the' should be filtered"
    assert v_sw <= 5, "max_vocab cap violated"

    print("[PASS] All 5 smoke/unit tests passed for pure-NumPy cooccurrence.py!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pure-NumPy Word-Context Co-occurrence Demo & Tests")
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export toy demo similarities to results.csv (disabled by default to avoid overwriting notebook results.csv).",
    )
    args = parser.parse_args()

    run_smoke_tests()

    demo_corpus = [
        "the doctor treats the patient",
        "the physician treats the patient",
        "the doctor works in the hospital",
        "the physician works in the clinic",
        "the cat eats the fish",
        "the dog eats the meat",
    ]
    w2i, i2w, v_size, tok_corpus = build_vocabulary(demo_corpus, stopwords=DEFAULT_STOPWORDS)
    X = build_cooccurrence_matrix(tok_corpus, w2i, v_size, window_size=2)
    nz, tot, sp = compute_sparsity(X)
    print(f"\nDemo Vocabulary size (stopwords removed): {v_size}")
    print(f"Matrix shape: {X.shape} | Non-zero: {nz}/{tot} | Sparsity: {sp:.2%}")

    top_5 = most_similar("doctor", X, w2i, i2w, top_k=5)
    print("Top-5 most similar to 'doctor':")
    for w, s in top_5:
        print(f"  - {w}: {s:.4f}")

    if args.export:
        export_similarity_csv(top_5, output_path="results.csv")
        print("\nExported demo similarities to results.csv")
    else:
        print("\nNote: Skipped writing results.csv (run with --export or execute word_embedding.ipynb for full results.csv).")
