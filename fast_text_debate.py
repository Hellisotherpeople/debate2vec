"""debate2vec — Train, query, and cluster competitive debate word vectors.

Supports modern gensim 4 FastText/KeyedVectors (``.wv`` API) when ``gensim`` is
installed, and includes a built-in scikit-learn SVD distributional word-vector
backend so ``--demo`` runs cleanly without heavy native builds or large downloads.
"""

from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD

from card_clustering import cluster_cards, extract_cards_from_html5, parse_string

DEMO_SNIPPETS = [
    "critical theory and emancipatory praxis interrogate capitalism and neoliberal hegemony across global institutions",
    "revolutionary praxis challenges capitalist accumulation alienation and state sovereignty through collective solidarity",
    "postmodern critique examines biopolitics discourse power sovereignty and institutional discipline in modern governance",
    "hegemony stability theory argues american military deterrence prevents nuclear escalation and regional proliferation",
    "reducing conventional arms sales curtails regional escalation proxy warfare and civilian casualties in conflict zones",
    "foreign military sales sustain allied deterrence and defense industrial capacity while creating arms proliferation risks",
    "carbon pricing and renewable energy subsidies accelerate decarbonization climate mitigation and grid resilience",
    "climate mitigation treaties require multilateral diplomacy environmental regulation and clean technology transfer",
    "fossil fuel subsidies intensify ecological crisis drought climate migration and global environmental instability",
    "federalism protects state policy experimentation constitutional checks and local democratic accountability",
    "judicial federalism constrains executive overreach and preserves statutory interpretation under constitutional law",
    "topicality frameworks ensure fair debate limits predictable ground and competitive education for affirmative and negative teams",
]


class DistributionalWordVectors:
    """Lightweight PPMI + TruncatedSVD word vectors with a gensim-4-like API."""

    def __init__(self, vocab: list[str], embeddings: np.ndarray) -> None:
        self.index_to_key = list(vocab)
        self.key_to_index = {word: idx for idx, word in enumerate(vocab)}
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.vectors = embeddings / norms

    @classmethod
    def train(
        cls,
        sentences: Sequence[Sequence[str]],
        *,
        vector_size: int = 16,
        window: int = 4,
        min_count: int = 1,
        random_state: int = 42,
    ) -> "DistributionalWordVectors":
        counts: Counter[str] = Counter(w for sent in sentences for w in sent)
        vocab = sorted(w for w, c in counts.items() if c >= min_count)
        if not vocab:
            raise ValueError("Vocabulary is empty after applying min_count.")
        idx_map = {w: i for i, w in enumerate(vocab)}
        v = len(vocab)
        cooc = np.zeros((v, v), dtype=np.float64)

        for sent in sentences:
            filtered = [idx_map[w] for w in sent if w in idx_map]
            for pos, center in enumerate(filtered):
                start = max(0, pos - window)
                end = min(len(filtered), pos + window + 1)
                for ctx_pos in range(start, end):
                    if ctx_pos == pos:
                        continue
                    dist = abs(ctx_pos - pos)
                    cooc[center, filtered[ctx_pos]] += 1.0 / dist

        total = float(cooc.sum())
        if total > 0:
            row_sums = cooc.sum(axis=1, keepdims=True)
            col_sums = cooc.sum(axis=0, keepdims=True)
            expected = (row_sums @ col_sums) / total
            with np.errstate(divide="ignore", invalid="ignore"):
                pmi = np.log2(np.where(cooc > 0, cooc / np.maximum(expected, 1e-12), 1.0))
            ppmi = np.maximum(pmi, 0.0)
        else:
            ppmi = cooc

        n_components = max(1, min(vector_size, v - 1))
        if v <= 2:
            emb = np.eye(v, dtype=np.float64)
        else:
            svd = TruncatedSVD(n_components=n_components, random_state=random_state)
            emb = svd.fit_transform(ppmi)
        return cls(vocab, emb)

    def __contains__(self, word: str) -> bool:
        return word in self.key_to_index

    def similarity(self, w1: str, w2: str) -> float:
        i1 = self.key_to_index[w1]
        i2 = self.key_to_index[w2]
        return float(np.dot(self.vectors[i1], self.vectors[i2]))

    def most_similar(self, word: str, topn: int = 10) -> list[tuple[str, float]]:
        if word not in self.key_to_index:
            raise KeyError(f"Word {word!r} not in vocabulary.")
        idx = self.key_to_index[word]
        scores = self.vectors @ self.vectors[idx]
        order = np.argsort(scores)[::-1]
        results: list[tuple[str, float]] = []
        for cand in order:
            if int(cand) == idx:
                continue
            results.append((self.index_to_key[int(cand)], float(scores[int(cand)])))
            if len(results) >= topn:
                break
        return results

    def save_word2vec_format(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            fh.write(f"{len(self.index_to_key)} {self.vectors.shape[1]}\n")
            for word, vec in zip(self.index_to_key, self.vectors):
                vals = " ".join(f"{x:.6f}" for x in vec)
                fh.write(f"{word} {vals}\n")

    @classmethod
    def load_word2vec_format(cls, input_path: Path) -> "DistributionalWordVectors":
        vocab: list[str] = []
        rows: list[list[float]] = []
        with input_path.open("r", encoding="utf-8") as fh:
            header = fh.readline().strip().split()
            if len(header) != 2:
                raise ValueError(f"Invalid word2vec header in {input_path}")
            for line in fh:
                parts = line.rstrip().split()
                if len(parts) < 2:
                    continue
                vocab.append(parts[0])
                rows.append([float(x) for x in parts[1:]])
        return cls(vocab, np.asarray(rows, dtype=np.float64))


def load_corpus_sentences(corpus_path: Path) -> list[list[str]]:
    """Read whitespace-tokenized sentences from a plain-text corpus."""
    sentences: list[list[str]] = []
    with corpus_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            cleaned = parse_string(line)
            if cleaned:
                sentences.append(cleaned.split())
    return sentences


def train_vectors(
    sentences: Sequence[Sequence[str]],
    *,
    vector_size: int = 100,
    min_count: int = 5,
    epochs: int = 20,
    window: int = 5,
    backend: str = "auto",
):
    """Train word vectors using gensim 4 FastText (if installed) or SVD fallback."""
    use_gensim = backend == "gensim"
    if backend == "auto":
        try:
            import gensim  # noqa: F401

            use_gensim = True
        except ImportError:
            use_gensim = False

    if use_gensim:
        from gensim.models import FastText

        model = FastText(
            sentences=list(sentences),
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            sg=1,
            min_n=0,
            max_n=0,
            epochs=epochs,
            seed=42,
        )
        return model.wv

    return DistributionalWordVectors.train(
        sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
    )


def load_vectors(model_path: Path):
    """Load saved vectors via gensim 4 (KeyedVectors/FastText) or text word2vec format."""
    try:
        from gensim.models import FastText, KeyedVectors

        if model_path.suffix == ".bin":
            try:
                return FastText.load_fasttext_format(str(model_path)).wv
            except Exception:
                return KeyedVectors.load_word2vec_format(str(model_path), binary=True)
        if model_path.suffix in {".vec", ".txt"}:
            return KeyedVectors.load_word2vec_format(str(model_path), binary=False)
        loaded = FastText.load(str(model_path))
        return loaded.wv if hasattr(loaded, "wv") else loaded
    except ImportError:
        return DistributionalWordVectors.load_word2vec_format(model_path)


def run_demo(query_words: Sequence[str], top_k: int = 5) -> int:
    """Train demo word vectors and cluster bundled competitive debate snippets."""
    sentences = [parse_string(s).split() for s in DEMO_SNIPPETS]
    wv = train_vectors(sentences, vector_size=12, min_count=1, epochs=30, backend="svd")

    print(
        f"debate2vec Demo — trained {wv.vectors.shape[1]}d vectors on "
        f"{len(DEMO_SNIPPETS)} debate snippets ({len(wv.index_to_key)} unique terms)\n"
    )

    for word in query_words:
        w = word.lower()
        if w not in wv:
            print(f"Nearest neighbors for {w!r}: (not in demo vocabulary)")
            continue
        neighbors = wv.most_similar(w, topn=top_k)
        formatted = ", ".join(f"{term} ({score:.3f})" for term, score in neighbors)
        print(f"Nearest neighbors for {w!r}:\n  {formatted}")

    if "capitalism" in wv and "praxis" in wv and "climate" in wv:
        print(
            f"\nCosine similarity: sim('praxis', 'capitalism') = {wv.similarity('praxis', 'capitalism'):.3f} | "
            f"sim('praxis', 'climate') = {wv.similarity('praxis', 'climate'):.3f}"
        )

    labels, _, top_terms = cluster_cards(DEMO_SNIPPETS, n_clusters=4)
    print("\nDebate snippet clusters (TF-IDF + KMeans):")
    for cid in range(len(top_terms)):
        members = [i for i, lbl in enumerate(labels) if lbl == cid]
        print(f"  Cluster {cid} ({len(members)} cards) — top terms: {', '.join(top_terms[cid])}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="debate2vec",
        description="Word vectors and card clustering tools for competitive debate evidence.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Train and inspect word vectors + card clusters on bundled debate snippets.",
    )
    parser.add_argument(
        "--extract",
        metavar="HTML5_PATH",
        help="Extract normalized debate cards from pandoc .html5 file/directory/glob.",
    )
    parser.add_argument(
        "--train",
        metavar="CORPUS_TXT",
        help="Train word vectors from a plain-text debate corpus (one card per line).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="Path to a trained vector file (.vec, .txt, .bin, or gensim model) to query.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("debate2vec.vec"),
        help="Output path for --extract or --train (default: debate2vec.vec).",
    )
    parser.add_argument(
        "--word",
        action="append",
        dest="words",
        help="Query nearest neighbors for one or more words (repeatable).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of nearest neighbors to display (default: 5).",
    )
    parser.add_argument(
        "--vector-size",
        type=int,
        default=100,
        help="Embedding dimensionality for --train (default: 100).",
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=5,
        help="Minimum word frequency for --train (default: 5).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Training epochs when using gensim FastText (default: 20).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "gensim", "svd"],
        default="auto",
        help="Training backend (default: auto, prefers gensim 4 when installed).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.demo:
        queries = args.words or ["praxis", "arms", "climate"]
        return run_demo(queries, top_k=args.top_k)

    if args.extract:
        out = args.output if args.output != Path("debate2vec.vec") else Path("debate2vec.txt")
        count = extract_cards_from_html5(args.extract, out)
        print(f"Extracted {count} debate cards to {out}.")
        return 0

    if args.train:
        sentences = load_corpus_sentences(Path(args.train))
        wv = train_vectors(
            sentences,
            vector_size=args.vector_size,
            min_count=args.min_count,
            epochs=args.epochs,
            backend=args.backend,
        )
        wv.save_word2vec_format(args.output)
        print(
            f"Saved {len(wv.index_to_key)} word vectors ({wv.vectors.shape[1]}d) to {args.output}."
        )
        if args.words:
            for word in args.words:
                neighbors = wv.most_similar(word.lower(), topn=args.top_k)
                print(word, "->", [(t, round(float(s), 4)) for t, s in neighbors])
        return 0

    if args.model:
        wv = load_vectors(args.model)
        queries = args.words or ["praxis"]
        for word in queries:
            w = word.lower()
            if w not in wv:
                print(f"{w!r} not in vocabulary.")
                continue
            neighbors = wv.most_similar(w, topn=args.top_k)
            print(f"Nearest neighbors for {w!r}:")
            for term, score in neighbors:
                print(f"  {term:24s} {float(score):.4f}")
        return 0

    print(
        "Error: pass --demo, --extract <path>, --train <corpus.txt>, or --model <path>.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
