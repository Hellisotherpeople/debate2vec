"""Debate card preprocessing, corpus extraction, and clustering utilities."""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
import string
from typing import Sequence

from bs4 import BeautifulSoup
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import jaccard_score
from sklearn.metrics.pairwise import cosine_similarity


def parse_string(text: str | None) -> str:
    """Lowercase and strip token-boundary punctuation from debate card text."""
    if not text:
        return ""
    tokens = [tok.lower().strip(string.punctuation) for tok in text.split()]
    return " ".join(tok for tok in tokens if tok)


def select_parser(preferred: str = "auto") -> str:
    if preferred != "auto":
        return preferred
    try:
        import lxml  # noqa: F401

        return "lxml"
    except ImportError:
        return "html.parser"


def extract_cards_from_html5(
    input_path: str | Path,
    output_file: str | Path,
    *,
    min_chars: int = 200,
    parser: str = "auto",
    append: bool = False,
) -> int:
    """Extract unique normalized debate cards from pandoc HTML5 files."""
    candidate = Path(input_path)
    if candidate.is_dir():
        files = sorted(candidate.glob("*.html5"))
    elif candidate.is_file():
        files = [candidate]
    else:
        files = sorted(Path(p) for p in glob.glob(str(input_path)))

    seen: set[str] = set()
    num_cards = 0
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    bs_parser = select_parser(parser)

    with out_path.open(mode, encoding="utf-8") as fh:
        for file_path in files:
            soup = BeautifulSoup(file_path.read_text(encoding="utf-8", errors="replace"), bs_parser)
            for h4 in soup.find_all("h4"):
                first_p = h4.find_next("p")
                second_p = first_p.find_next("p") if first_p is not None else None
                if second_p is None:
                    continue
                card_str = parse_string(second_p.get_text())
                if len(card_str) >= min_chars and card_str not in seen:
                    seen.add(card_str)
                    fh.write(card_str + "\n")
                    num_cards += 1

    return num_cards


def cluster_cards(
    texts: Sequence[str],
    *,
    n_clusters: int = 3,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[list[str]]]:
    """Cluster debate cards with TF-IDF + KMeans and compute pairwise cosine similarity."""
    cleaned = [parse_string(t) for t in texts]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(cleaned)
    k = max(1, min(n_clusters, len(cleaned)))
    km = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
    labels = km.fit_predict(matrix)
    sim_matrix = cosine_similarity(matrix)

    feature_names = vectorizer.get_feature_names_out()
    top_terms: list[list[str]] = []
    for centroid in km.cluster_centers_:
        top_idx = np.argsort(centroid)[::-1][:5]
        top_terms.append([str(feature_names[i]) for i in top_idx if centroid[i] > 0])

    return labels, sim_matrix, top_terms


def token_jaccard(text_a: str, text_b: str) -> float:
    """Compute binary token Jaccard similarity using modern sklearn.metrics.jaccard_score."""
    tokens_a = set(parse_string(text_a).split())
    tokens_b = set(parse_string(text_b).split())
    vocab = sorted(tokens_a | tokens_b)
    if not vocab:
        return 0.0
    vec_a = [1 if w in tokens_a else 0 for w in vocab]
    vec_b = [1 if w in tokens_b else 0 for w in vocab]
    return float(jaccard_score(vec_a, vec_b))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract normalized debate cards from pandoc .html5 files."
    )
    parser.add_argument("-i", "--input", required=True, help="HTML5 file, directory, or glob.")
    parser.add_argument("-o", "--output", default="debate2vec.txt", help="Output corpus text file.")
    parser.add_argument("--min-chars", type=int, default=200, help="Minimum card length in characters.")
    args = parser.parse_args(argv)
    count = extract_cards_from_html5(args.input, args.output, min_chars=args.min_chars)
    print(f"Written to {args.output} ({count} cards processed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
