"""Pure-Python N-gram Language Model implementation for Lab 02.

Implements unigram, bigram, trigram (arbitrary n >= 1) language models using
only Python standard library primitives (Counter, defaultdict, math, re),
with Maximum Likelihood Estimation (k=0) and Add-k smoothing (k > 0).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple, Union

SentenceInput = Union[str, Sequence[str]]

_HTML_BREAK_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"[.!?;\n]+")
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+")


def clean_text(text: str) -> str:
    """Remove HTML line breaks (common in IMDb reviews) and normalize whitespace."""
    text = _HTML_BREAK_RE.sub(". ", text)
    return " ".join(text.split())


def tokenize(text: str) -> List[str]:
    """Lowercase regex word tokenizer (pure Python, no external corpora needed)."""
    return _TOKEN_RE.findall(clean_text(text).lower())


def tokenize_sentences(documents: Iterable[str]) -> List[List[str]]:
    """Split raw documents into sentences and tokenize each non-empty sentence.

    Uses a single consistent regex pipeline across all experiments so corpus
    statistics, language model training, perplexity evaluation, and applications
    operate on identical token sequences.
    """
    tokenized_sentences: List[List[str]] = []
    for doc in documents:
        if not doc:
            continue
        cleaned = _HTML_BREAK_RE.sub(". ", doc)
        for raw_sent in _SENT_SPLIT_RE.split(cleaned):
            tokens = _TOKEN_RE.findall(raw_sent.lower())
            if tokens:
                tokenized_sentences.append(tokens)
    return tokenized_sentences


class NGramLanguageModel:
    """N-gram Language Model with Add-k smoothing and <UNK> handling."""

    UNK = "<UNK>"
    START = "<s>"
    END = "</s>"

    def __init__(
        self,
        n: int,
        k_smoothing: float = 1.0,
        unk_threshold: int = 2,
    ) -> None:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        if k_smoothing < 0.0:
            raise ValueError(f"k_smoothing must be >= 0.0, got {k_smoothing}")
        if unk_threshold < 1:
            raise ValueError(f"unk_threshold must be >= 1, got {unk_threshold}")

        self.n = n
        self.k = float(k_smoothing)
        self.unk_threshold = int(unk_threshold)

        self.vocab: set[str] = set()
        self.vocab_size: int = 0
        self.ngram_counts: Counter[Tuple[str, ...]] = Counter()
        self.context_counts: Counter[Tuple[str, ...]] = Counter()

    def set_smoothing(self, k_smoothing: float) -> None:
        """Update Add-k smoothing parameter without refitting n-gram counts."""
        if k_smoothing < 0.0:
            raise ValueError(f"k_smoothing must be >= 0.0, got {k_smoothing}")
        self.k = float(k_smoothing)

    def _to_tokens(self, sentence: SentenceInput) -> List[str]:
        if isinstance(sentence, str):
            return tokenize(sentence)
        return [
            tok if tok in (self.START, self.END, self.UNK) else str(tok).lower()
            for tok in sentence
        ]

    def _pad_sequence(self, tokens: Sequence[str]) -> List[str]:
        """Pad sequence with (n - 1) start tokens and 1 end token.

        For n=1 (unigram), pad_len=0 so <s> is never counted or predicted.
        For every n >= 1, the number of predicted positions is len(tokens) + 1.
        """
        pad_len = self.n - 1
        return [self.START] * pad_len + list(tokens) + [self.END]

    def _replace_oov(self, tokens: Sequence[str]) -> List[str]:
        """Map out-of-vocabulary tokens to <UNK> (preserving <s> if present)."""
        return [
            tok if (tok == self.START or tok in self.vocab) else self.UNK
            for tok in tokens
        ]

    def _normalize_context(self, context: SentenceInput) -> Tuple[str, ...]:
        """Normalize an input context to length (n - 1) and map OOV tokens to <UNK>."""
        pad_len = self.n - 1
        if pad_len == 0:
            return ()
        tokens = self._to_tokens(context)
        if len(tokens) >= pad_len:
            ctx_tokens = tokens[-pad_len:]
        else:
            ctx_tokens = [self.START] * (pad_len - len(tokens)) + tokens
        return tuple(self._replace_oov(ctx_tokens))

    def _normalize_word(self, word: str) -> str:
        if word in (self.END, self.UNK):
            return word
        w = str(word).lower()
        return w if w in self.vocab else self.UNK

    def build_vocabulary(self, corpus_sentences: Iterable[SentenceInput]) -> None:
        """Build vocabulary keeping words with frequency >= unk_threshold."""
        word_freq: Counter[str] = Counter()
        for sentence in corpus_sentences:
            word_freq.update(self._to_tokens(sentence))

        self.vocab = {
            word for word, count in word_freq.items() if count >= self.unk_threshold
        }
        self.vocab.add(self.UNK)
        self.vocab.add(self.END)
        self.vocab.discard(self.START)
        self.vocab_size = len(self.vocab)

    def count_ngrams(self, corpus_sentences: Iterable[SentenceInput]) -> None:
        """Count n-grams and (n - 1)-gram contexts across the corpus."""
        self.ngram_counts.clear()
        self.context_counts.clear()

        n = self.n
        start_idx = n - 1
        ngram_counts = self.ngram_counts
        context_counts = self.context_counts

        for sentence in corpus_sentences:
            tokens = self._replace_oov(self._to_tokens(sentence))
            padded = self._pad_sequence(tokens)

            for i in range(start_idx, len(padded)):
                context = tuple(padded[i - start_idx : i]) if start_idx > 0 else ()
                word = padded[i]
                ngram_counts[context + (word,)] += 1
                context_counts[context] += 1

    def fit(self, corpus_sentences: Sequence[SentenceInput]) -> "NGramLanguageModel":
        """Fit vocabulary and n-gram counts on the training corpus."""
        sentences = list(corpus_sentences)
        self.build_vocabulary(sentences)
        self.count_ngrams(sentences)
        return self

    def probability(self, context: SentenceInput, word: str) -> float:
        """Compute P(word | context) with Add-k smoothing (k=0 gives MLE)."""
        norm_ctx = self._normalize_context(context)
        norm_word = self._normalize_word(word)

        ngram = norm_ctx + (norm_word,)
        numerator = self.ngram_counts[ngram] + self.k
        denominator = self.context_counts[norm_ctx] + (self.k * self.vocab_size)

        if denominator == 0.0 or numerator == 0.0:
            return 0.0
        return numerator / denominator

    def log_probability(self, context: SentenceInput, word: str) -> float:
        """Compute natural log probability ln P(word | context)."""
        prob = self.probability(context, word)
        if prob <= 0.0:
            return -math.inf
        return math.log(prob)

    def sentence_log_probability(self, sentence: SentenceInput) -> float:
        """Compute total natural log probability of a sentence (including </s>)."""
        tokens = self._replace_oov(self._to_tokens(sentence))
        padded = self._pad_sequence(tokens)

        start_idx = self.n - 1
        k = self.k
        k_v = k * self.vocab_size
        ngram_counts = self.ngram_counts
        context_counts = self.context_counts

        log_prob = 0.0
        for i in range(start_idx, len(padded)):
            context = tuple(padded[i - start_idx : i]) if start_idx > 0 else ()
            word = padded[i]

            numerator = ngram_counts[context + (word,)] + k
            denominator = context_counts[context] + k_v
            if numerator == 0.0 or denominator == 0.0:
                return -math.inf
            log_prob += math.log(numerator / denominator)

        return log_prob

    def sentence_probability(
        self, sentence: SentenceInput, log_prob: bool = False
    ) -> float:
        """Compute sentence probability (or log probability if log_prob=True)."""
        lp = self.sentence_log_probability(sentence)
        if log_prob:
            return lp
        if math.isinf(lp) and lp < 0:
            return 0.0
        return math.exp(lp)

    def perplexity(self, corpus_sentences: Iterable[SentenceInput]) -> float:
        """Compute corpus-level Perplexity = exp(-(1/N) * sum ln P(w_i | ctx_i)).

        Returns math.inf if any n-gram receives zero probability (e.g., MLE on
        unseen n-grams).
        """
        start_idx = self.n - 1
        k = self.k
        k_v = k * self.vocab_size
        ngram_counts = self.ngram_counts
        context_counts = self.context_counts

        total_log_prob = 0.0
        total_predicted_tokens = 0

        for sentence in corpus_sentences:
            tokens = self._replace_oov(self._to_tokens(sentence))
            padded = self._pad_sequence(tokens)

            for i in range(start_idx, len(padded)):
                context = tuple(padded[i - start_idx : i]) if start_idx > 0 else ()
                word = padded[i]

                numerator = ngram_counts[context + (word,)] + k
                denominator = context_counts[context] + k_v
                if numerator == 0.0 or denominator == 0.0:
                    return math.inf
                total_log_prob += math.log(numerator / denominator)
                total_predicted_tokens += 1

        if total_predicted_tokens == 0:
            return math.inf
        return math.exp(-total_log_prob / total_predicted_tokens)

    def unseen_ngram_rate(
        self, corpus_sentences: Iterable[SentenceInput]
    ) -> Dict[str, float]:
        """Measure fraction of unseen n-grams and unseen contexts on a corpus."""
        start_idx = self.n - 1
        ngram_counts = self.ngram_counts
        context_counts = self.context_counts

        total_events = 0
        unseen_ngrams = 0
        unseen_contexts = 0

        for sentence in corpus_sentences:
            tokens = self._replace_oov(self._to_tokens(sentence))
            padded = self._pad_sequence(tokens)
            for i in range(start_idx, len(padded)):
                context = tuple(padded[i - start_idx : i]) if start_idx > 0 else ()
                word = padded[i]
                total_events += 1
                if ngram_counts[context + (word,)] == 0:
                    unseen_ngrams += 1
                if context_counts[context] == 0:
                    unseen_contexts += 1

        if total_events == 0:
            return {
                "total_events": 0,
                "unseen_ngrams": 0,
                "unseen_ngram_rate": 0.0,
                "unseen_contexts": 0,
                "unseen_context_rate": 0.0,
            }

        return {
            "total_events": total_events,
            "unseen_ngrams": unseen_ngrams,
            "unseen_ngram_rate": unseen_ngrams / total_events,
            "unseen_contexts": unseen_contexts,
            "unseen_context_rate": unseen_contexts / total_events,
        }

    def next_word_distribution(self, context: SentenceInput) -> Dict[str, float]:
        """Return full probability distribution P(w | context) over self.vocab.

        Applies OOV replacement to the context (preserving <s>).
        """
        norm_ctx = self._normalize_context(context)
        k = self.k
        denominator = self.context_counts[norm_ctx] + (k * self.vocab_size)
        ngram_counts = self.ngram_counts

        if denominator == 0.0:
            return {word: 0.0 for word in sorted(self.vocab)}

        dist = {
            word: (ngram_counts[norm_ctx + (word,)] + k) / denominator
            for word in self.vocab
        }
        return dict(sorted(dist.items(), key=lambda item: (-item[1], item[0])))

    def predict_next_word(
        self,
        context: SentenceInput,
        top_k: int = 5,
        exclude_special: bool = True,
    ) -> List[Tuple[str, float]]:
        """Predict top-k most probable next words given context."""
        dist = self.next_word_distribution(context)
        excluded = {self.UNK, self.END, self.START} if exclude_special else set()
        results: List[Tuple[str, float]] = []
        for word, prob in dist.items():
            if word in excluded:
                continue
            results.append((word, prob))
            if len(results) >= top_k:
                break
        return results

    def rank_continuations(
        self,
        context: SentenceInput,
        continuations: Sequence[SentenceInput],
        include_eos: bool = True,
        sort_by: str = "avg_log_prob",
    ) -> List[Dict[str, object]]:
        """Score and rank candidate continuations given a prefix context.

        Reports both total_log_prob and length-normalized avg_log_prob so
        continuations of different lengths can be compared fairly.
        """
        ctx_tokens = self._replace_oov(self._to_tokens(context))
        start_pad = [self.START] * (self.n - 1)
        start_idx = self.n - 1
        k = self.k
        k_v = k * self.vocab_size
        ngram_counts = self.ngram_counts
        context_counts = self.context_counts

        ranked: List[Dict[str, object]] = []
        for cont in continuations:
            cont_tokens = self._replace_oov(self._to_tokens(cont))
            suffix = cont_tokens + ([self.END] if include_eos else [])
            full_seq = start_pad + ctx_tokens + suffix
            eval_start = start_idx + len(ctx_tokens)
            num_tokens = len(full_seq) - eval_start

            total_lp = 0.0
            for i in range(eval_start, len(full_seq)):
                ctx = tuple(full_seq[i - start_idx : i]) if start_idx > 0 else ()
                word = full_seq[i]
                numerator = ngram_counts[ctx + (word,)] + k
                denominator = context_counts[ctx] + k_v
                if numerator == 0.0 or denominator == 0.0:
                    total_lp = -math.inf
                    break
                total_lp += math.log(numerator / denominator)

            if num_tokens == 0 or math.isinf(total_lp):
                avg_lp = -math.inf
            else:
                avg_lp = total_lp / num_tokens

            ranked.append(
                {
                    "continuation": cont if isinstance(cont, str) else " ".join(cont),
                    "num_tokens": num_tokens,
                    "total_log_prob": total_lp,
                    "avg_log_prob": avg_lp,
                }
            )

        if sort_by not in ("avg_log_prob", "total_log_prob"):
            raise ValueError(f"Unsupported sort_by='{sort_by}'")

        ranked.sort(key=lambda row: float(row[sort_by]), reverse=True)
        return ranked


if __name__ == "__main__":
    train_corpus = [
        "the movie was great and the acting was great.",
        "the movie was good and the story was good.",
        "the acting was great and the director was good.",
        "this film is great and the cast is good.",
        "the story was boring and the plot was weak.",
        "the movie was terrible and a rareword appeared.",
    ]
    test_corpus = [
        "the movie was great.",
        "the director made an unseenfilm yesterday.",
    ]

    # 1. Probability sums == 1.0 for n = 1, 2, 3 (seen and unseen contexts)
    for n in (1, 2, 3):
        lm = NGramLanguageModel(n=n, k_smoothing=0.1, unk_threshold=2).fit(train_corpus)

        if n == 1:
            assert lm.START not in lm.vocab, "Unigram vocab must not include <s>"
            assert (lm.START,) not in lm.ngram_counts, "Unigram must not count <s>"
            expected_tokens = sum(len(tokenize(s)) + 1 for s in train_corpus)
            assert lm.context_counts[()] == expected_tokens, (
                f"Unigram count mismatch: {lm.context_counts[()]} != {expected_tokens}"
            )
            seen_ctx: Sequence[str] = ()
            unseen_ctx: Sequence[str] = ()
        elif n == 2:
            seen_ctx = ["the"]
            unseen_ctx = ["brandnewtoken"]
        else:
            seen_ctx = ["the", "movie"]
            unseen_ctx = ["great", "movie"]  # in-vocab words forming an unseen bigram context

        seen_sum = sum(lm.next_word_distribution(seen_ctx).values())
        unseen_sum = sum(lm.next_word_distribution(unseen_ctx).values())
        assert math.isclose(seen_sum, 1.0, rel_tol=1e-9, abs_tol=1e-9), (
            f"n={n} seen context prob sum = {seen_sum}"
        )
        assert math.isclose(unseen_sum, 1.0, rel_tol=1e-9, abs_tol=1e-9), (
            f"n={n} unseen context prob sum = {unseen_sum}"
        )

        # Finite perplexity when k > 0
        ppl = lm.perplexity(test_corpus)
        assert math.isfinite(ppl) and ppl > 0.0, f"n={n} Add-k PPL not finite: {ppl}"
        print(
            f"[PASS] n={n} Add-k: sum(seen)={seen_sum:.6f}, "
            f"sum(unseen)={unseen_sum:.6f}, test_ppl={ppl:.2f}"
        )

    # 2. MLE (k=0) returns 0.0 / -inf / inf cleanly without crashing
    unseen_sent = "great movie was the"
    for n in (1, 2, 3):
        mle = NGramLanguageModel(n=n, k_smoothing=0.0, unk_threshold=2).fit(train_corpus)
        if n > 1:
            p_unseen = mle.probability(["great", "movie"], "the")
            assert p_unseen == 0.0, f"MLE unseen prob should be 0.0, got {p_unseen}"
            assert mle.log_probability(["great", "movie"], "the") == -math.inf
            assert mle.sentence_log_probability(unseen_sent) == -math.inf
            assert mle.sentence_probability(unseen_sent) == 0.0
            assert math.isinf(mle.perplexity([unseen_sent]))
        train_ppl = mle.perplexity(train_corpus)
        assert math.isfinite(train_ppl) and train_ppl > 0.0
        print(f"[PASS] n={n} MLE (k=0): train_ppl={train_ppl:.2f}, zero-prob handled safely")

    # 3. <UNK> threshold=2 behavior (both in fit and in context lookup)
    bigram = NGramLanguageModel(n=2, k_smoothing=0.1, unk_threshold=2).fit(train_corpus)
    assert "rareword" not in bigram.vocab, "Word with freq=1 should map to <UNK>"
    assert "movie" in bigram.vocab, "Word with freq>=2 should stay in vocab"
    assert bigram.ngram_counts[(bigram.UNK, "appeared")] == 0  # 'appeared' is also freq=1 -> (<UNK>, <UNK>)
    assert bigram.ngram_counts[(bigram.UNK, bigram.UNK)] >= 1, "<UNK> bigrams must be counted"
    dist_oov = bigram.next_word_distribution(["totally_oov_token"])
    dist_unk = bigram.next_word_distribution([bigram.UNK])
    assert dist_oov == dist_unk, "OOV context must map identically to <UNK> context"
    print(f"[PASS] <UNK> handling (threshold=2): vocab_size={bigram.vocab_size}, OOV context == <UNK>")

    # 4. Prediction and length-normalized continuation ranking
    top_preds = bigram.predict_next_word("the movie", top_k=3)
    assert top_preds[0][0] == "was", f"Expected 'was' after 'the movie', got {top_preds}"
    ranked = bigram.rank_continuations(
        "the movie",
        [
            "was great",
            "was great and the acting was great",
            "good the the the",
        ],
    )
    assert "avg_log_prob" in ranked[0] and "total_log_prob" in ranked[0]
    assert ranked[0]["continuation"] != "good the the the"
    print(f"[PASS] predict_next_word('the movie') -> {top_preds}")
    print("[PASS] rank_continuations (sorted by avg_log_prob):")
    for row in ranked:
        print(
            f"       - '{row['continuation']}' "
            f"(tokens={row['num_tokens']}, total_lp={row['total_log_prob']:.4f}, "
            f"avg_lp={row['avg_log_prob']:.4f})"
        )
    print("\nALL SMOKE TESTS PASSED!")
