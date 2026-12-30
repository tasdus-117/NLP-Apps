"""Reusable, leakage-free text preprocessing and feature extraction utilities for Lab 04 (IMDb Sentiment Classification).

Design principles:
- Zero data leakage: vectorizers (BoW / TF-IDF) and embeddings are ALWAYS fitted strictly on X_train,
  and only `.transform()` is called on X_test.
- Sentiment-aware stopword filtering: `NEGATION_SAFE_STOPWORDS` removes high-frequency English
  function words while explicitly preserving negation cues ("not", "no", "never", "nor", "n't", ...).
- Offline reproducibility: `load_imdb_splits()` defaults to reading `stanfordnlp/imdb` from the local
  HuggingFace cache (`HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`).
"""

from __future__ import annotations

import html
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)

# Negation tokens that reverse or attenuate sentiment polarity and MUST NOT be
# blindly stripped during stopword removal in sentiment analysis.
NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "not",
        "no",
        "never",
        "nor",
        "n't",
        "neither",
        "cannot",
        "none",
        "nothing",
        "nowhere",
    }
)

# Subset of scikit-learn's built-in English stopwords with negation cues removed.
NEGATION_SAFE_STOPWORDS: List[str] = sorted(set(ENGLISH_STOP_WORDS) - NEGATION_WORDS)

_BR_TAG_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_W2V_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def clean_text(text: Optional[str]) -> str:
    """Clean a raw IMDb review string while preserving natural word order and negation cues.

    Steps:
    1. Handle None/non-string inputs gracefully.
    2. Unescape HTML entities (e.g. ``&amp;``, ``&#39;``).
    3. Replace HTML line breaks (``<br />``, ``<br>``) and stray tags with spaces.
    4. Collapse consecutive whitespace into a single space and strip ends.
    """
    if text is None:
        return ""
    cleaned = html.unescape(str(text))
    cleaned = _BR_TAG_RE.sub(" ", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def clean_corpus(texts: Iterable[Optional[str]]) -> List[str]:
    """Apply `clean_text` across an iterable of documents."""
    return [clean_text(t) for t in texts]


def tokenize_for_w2v(text: Optional[str]) -> List[str]:
    """Lowercase and tokenize cleaned text into word tokens for Word2Vec training.

    Preserves negation words (e.g., ``not``, ``no``, ``never``, ``don't``) and
    discards punctuation/numbers so embeddings focus on lexical semantics.
    """
    return _W2V_TOKEN_RE.findall(clean_text(text).lower())


def load_imdb_splits(
    clean: bool = True,
    offline: bool = True,
) -> Tuple[List[str], List[int], List[str], List[int]]:
    """Load the standard 25,000 train / 25,000 test splits of `stanfordnlp/imdb`.

    Parameters
    ----------
    clean : bool, default=True
        If True, applies `clean_text` to every review once at load time.
    offline : bool, default=True
        If True, enforces local HuggingFace cache usage via `HF_HUB_OFFLINE=1`
        and `HF_DATASETS_OFFLINE=1` for reproducible offline execution.

    Returns
    -------
    X_train, y_train, X_test, y_test : tuple of lists
        25,000 training reviews/labels and 25,000 test reviews/labels.
    """
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    from datasets import load_dataset

    dataset = load_dataset("stanfordnlp/imdb")
    X_train = list(dataset["train"]["text"])
    y_train = [int(y) for y in dataset["train"]["label"]]
    X_test = list(dataset["test"]["text"])
    y_test = [int(y) for y in dataset["test"]["label"]]

    if clean:
        X_train = clean_corpus(X_train)
        X_test = clean_corpus(X_test)

    return X_train, y_train, X_test, y_test


def inspect_dataset(
    texts: Sequence[Optional[str]],
    labels: Sequence[Optional[int]],
    name: str = "split",
) -> Dict[str, Any]:
    """Compute comprehensive data quality, class balance, duplicate, and length statistics.

    Returns a dictionary containing:
    - ``name``, ``num_samples``, ``num_classes``
    - ``class_counts``, ``class_percentages``
    - ``missing_texts`` (None or blank), ``missing_labels`` (None/NaN)
    - ``num_duplicates`` (exact duplicate text entries inside this split)
    - ``length_stats``: ``min``, ``p25``, ``median``, ``mean``, ``p75``, ``p90``, ``p95``, ``max``
    """
    n_samples = len(texts)
    if len(labels) != n_samples:
        raise ValueError(f"Mismatched lengths: {n_samples} texts vs {len(labels)} labels")

    missing_texts = sum(1 for t in texts if t is None or str(t).strip() == "")
    missing_labels = sum(
        1
        for y in labels
        if y is None or (isinstance(y, float) and np.isnan(y))
    )

    valid_labels = [
        int(y)
        for y in labels
        if y is not None and not (isinstance(y, float) and np.isnan(y))
    ]
    unique_labels, counts = np.unique(valid_labels, return_counts=True)
    class_counts = {int(k): int(v) for k, v in zip(unique_labels, counts)}
    total_valid = sum(class_counts.values()) or 1
    class_percentages = {
        int(k): round(100.0 * v / total_valid, 2) for k, v in class_counts.items()
    }

    seen: set[str] = set()
    num_duplicates = 0
    lengths: List[int] = []
    for t in texts:
        s = "" if t is None else str(t)
        if s in seen:
            num_duplicates += 1
        else:
            seen.add(s)
        lengths.append(len(s.split()))

    len_arr = np.asarray(lengths, dtype=np.int64)
    length_stats = {
        "min": int(len_arr.min()) if n_samples else 0,
        "p25": float(np.percentile(len_arr, 25)) if n_samples else 0.0,
        "median": float(np.median(len_arr)) if n_samples else 0.0,
        "mean": round(float(len_arr.mean()), 2) if n_samples else 0.0,
        "p75": float(np.percentile(len_arr, 75)) if n_samples else 0.0,
        "p90": float(np.percentile(len_arr, 90)) if n_samples else 0.0,
        "p95": float(np.percentile(len_arr, 95)) if n_samples else 0.0,
        "max": int(len_arr.max()) if n_samples else 0,
    }

    return {
        "name": name,
        "num_samples": n_samples,
        "num_classes": len(class_counts),
        "class_counts": class_counts,
        "class_percentages": class_percentages,
        "missing_texts": missing_texts,
        "missing_labels": missing_labels,
        "num_duplicates": num_duplicates,
        "length_stats": length_stats,
    }


def count_cross_split_duplicates(
    train_texts: Sequence[str],
    test_texts: Sequence[str],
) -> Dict[str, int]:
    """Measure exact text overlap between train and test splits."""
    train_set = set(train_texts)
    test_set = set(test_texts)
    overlap_unique = train_set & test_set
    test_rows_in_train = sum(1 for t in test_texts if t in train_set)
    return {
        "unique_overlap": len(overlap_unique),
        "test_rows_in_train": test_rows_in_train,
    }


def _resolve_stopwords(
    stopwords_mode: Optional[Union[str, Sequence[str]]],
) -> Optional[Union[str, List[str]]]:
    """Resolve stopword mode into a scikit-learn compatible `stop_words` argument."""
    if stopwords_mode is None or stopwords_mode == "none":
        return None
    if isinstance(stopwords_mode, str):
        mode = stopwords_mode.lower()
        if mode == "negation_safe":
            return NEGATION_SAFE_STOPWORDS
        if mode == "english":
            return "english"
        raise ValueError(
            f"Unsupported stopwords_mode={stopwords_mode!r}. "
            "Expected 'negation_safe', 'english', 'none', or a custom word list."
        )
    return list(stopwords_mode)


def build_vectorizer(
    kind: str = "tfidf",
    *,
    ngram_range: Tuple[int, int] = (1, 1),
    max_features: Optional[int] = 10000,
    stopwords_mode: Optional[Union[str, Sequence[str]]] = "negation_safe",
    min_df: Union[int, float] = 1,
    max_df: Union[int, float] = 1.0,
    sublinear_tf: bool = False,
    dtype: Any = np.float32,
) -> Union[TfidfVectorizer, CountVectorizer]:
    """Construct a scikit-learn text vectorizer (`tfidf` or `bow`/`count`).

    Parameters
    ----------
    kind : {'tfidf', 'bow', 'count'}
        Type of sparse text representation.
    ngram_range : tuple of (int, int), default=(1, 1)
        Lower and upper boundary of extracted n-grams.
    max_features : int or None, default=10000
        Maximum vocabulary size (ordered by term frequency across the training corpus).
    stopwords_mode : {'negation_safe', 'english', 'none', None} or list[str], default='negation_safe'
        Stopword policy. `'negation_safe'` strips English stopwords while keeping
        negation terms (`not`, `no`, `never`, `nor`, `n't`, ...).
    min_df, max_df : int or float
        Document frequency cutoffs passed to scikit-learn.
    sublinear_tf : bool, default=False
        Apply sublinear TF scaling (`1 + log(tf)`) when `kind='tfidf'`.
    dtype : numpy dtype, default=np.float32
        Output sparse matrix dtype.
    """
    stop_words = _resolve_stopwords(stopwords_mode)
    common_kwargs: Dict[str, Any] = {
        "ngram_range": ngram_range,
        "max_features": max_features,
        "stop_words": stop_words,
        "min_df": min_df,
        "max_df": max_df,
        "lowercase": True,
        "dtype": dtype,
    }

    kind_norm = kind.lower()
    if kind_norm == "tfidf":
        return TfidfVectorizer(sublinear_tf=sublinear_tf, **common_kwargs)
    if kind_norm in {"bow", "count"}:
        return CountVectorizer(**common_kwargs)
    raise ValueError(f"Unsupported vectorizer kind={kind!r}. Expected 'tfidf' or 'bow'.")


def fit_transform_split(
    vectorizer: Union[TfidfVectorizer, CountVectorizer],
    X_train: Sequence[str],
    X_test: Sequence[str],
    *,
    apply_clean: bool = False,
):
    """Fit `vectorizer` STRICTLY on `X_train`, then transform `X_train` and `X_test`.

    Guarantees zero data leakage from test vocabulary or test IDF statistics.
    """
    train_docs = clean_corpus(X_train) if apply_clean else X_train
    test_docs = clean_corpus(X_test) if apply_clean else X_test

    X_train_vec = vectorizer.fit_transform(train_docs)
    X_test_vec = vectorizer.transform(test_docs)
    return X_train_vec, X_test_vec


def _run_smoke_tests() -> None:
    """Execute self-contained verification checks for cleaning, negation safety, and leakage."""
    print("Running Lab 04 preprocessing smoke tests...")

    # 1. HTML <br /> cleaning & whitespace normalization
    raw_sample = "  Great   movie!<br /><br/>Not&nbsp;bad at all.<BR>  Highly recommended.  "
    cleaned = clean_text(raw_sample)
    assert "<br" not in cleaned.lower(), f"HTML <br> tag leaked into cleaned text: {cleaned!r}"
    assert "  " not in cleaned, f"Extra whitespace remained: {cleaned!r}"
    assert cleaned == "Great movie! Not bad at all. Highly recommended.", f"Unexpected clean_text output: {cleaned!r}"
    print("[PASS] 1. clean_text removes <br /> tags, HTML entities, and normalizes whitespace.")

    # 2. Zero data leakage check: test-only tokens MUST NOT enter fitted vocabulary
    toy_train = ["this movie is great and exciting", "boring plot and awful acting"]
    toy_test = ["zyxwvut_test_only_token great movie"]
    vec_leak = build_vectorizer("tfidf", ngram_range=(1, 1), max_features=100, stopwords_mode="negation_safe")
    X_tr_v, X_te_v = fit_transform_split(vec_leak, toy_train, toy_test)
    assert "zyxwvut_test_only_token" not in vec_leak.vocabulary_, "DATA LEAKAGE: test-only token found in vocabulary!"
    assert "great" in vec_leak.vocabulary_, "Expected train token 'great' missing from vocabulary."
    assert X_tr_v.shape[1] == X_te_v.shape[1], "Feature dimension mismatch between train and test matrices."
    print("[PASS] 2. fit_transform_split prevents data leakage (test-only tokens excluded from vocab).")

    # 3. Negation-safe stopword preservation vs sklearn default 'english'
    for neg_tok in ("not", "no", "never", "nor", "n't"):
        assert neg_tok not in NEGATION_SAFE_STOPWORDS, f"Negation word {neg_tok!r} wrongly stripped!"

    neg_docs = ["this movie is not good", "this movie is not worth watching", "never boring"]
    vec_neg_safe = build_vectorizer("tfidf", ngram_range=(1, 2), max_features=100, stopwords_mode="negation_safe")
    vec_neg_safe.fit(neg_docs)
    assert "not" in vec_neg_safe.vocabulary_, "'not' should be kept with negation_safe stopwords."
    assert "not good" in vec_neg_safe.vocabulary_, "'not good' bigram should be kept with negation_safe stopwords."
    assert "not worth" in vec_neg_safe.vocabulary_, "'not worth' bigram should be kept with negation_safe stopwords."
    assert "never" in vec_neg_safe.vocabulary_, "'never' should be kept with negation_safe stopwords."

    vec_eng = build_vectorizer("tfidf", ngram_range=(1, 2), max_features=100, stopwords_mode="english")
    vec_eng.fit(neg_docs)
    assert "not" not in vec_eng.vocabulary_, "sklearn 'english' stopwords is expected to drop 'not'."
    assert "not good" not in vec_eng.vocabulary_, "sklearn 'english' stopwords drops 'not good'."
    print("[PASS] 3. NEGATION_SAFE_STOPWORDS preserves 'not', 'not good', 'not worth', 'never' (unlike 'english').")

    # 4. Dataset inspection check
    stats = inspect_dataset(["a b c", "a b c", "one two three four five"], [0, 0, 1], name="toy")
    assert stats["num_samples"] == 3
    assert stats["num_duplicates"] == 1
    assert stats["missing_texts"] == 0 and stats["missing_labels"] == 0
    assert stats["length_stats"]["min"] == 3 and stats["length_stats"]["max"] == 5
    print("[PASS] 4. inspect_dataset computes counts, duplicates, missing values, and length percentiles.")

    # 5. Offline IMDb cache verification
    X_train, y_train, X_test, y_test = load_imdb_splits(clean=True, offline=True)
    assert len(X_train) == 25000 and len(X_test) == 25000, "Unexpected IMDb split sizes."
    assert len(y_train) == 25000 and len(y_test) == 25000
    residual_br = sum(1 for t in X_train if "<br" in t.lower()) + sum(1 for t in X_test if "<br" in t.lower())
    assert residual_br == 0, f"Found {residual_br} residual <br> tags after cleaning."
    print(
        f"[PASS] 5. Offline IMDb cache verified: train={len(X_train):,}, test={len(X_test):,}, residual <br> tags=0."
    )
    print("All smoke tests passed successfully!")


if __name__ == "__main__":
    _run_smoke_tests()
