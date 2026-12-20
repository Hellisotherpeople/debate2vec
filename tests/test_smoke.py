from pathlib import Path

from card_clustering import cluster_cards, parse_string, token_jaccard
from fast_text_debate import (
    DEMO_SNIPPETS,
    DistributionalWordVectors,
    load_vectors,
    main,
)


def test_parse_string_and_jaccard():
    assert parse_string("This * is * a - string_example!") == "this is a string_example"
    assert token_jaccard("arms sales risk", "arms sales treaty") == 0.5


def test_svd_vectors_train_save_and_reload(tmp_path: Path):
    sentences = [parse_string(s).split() for s in DEMO_SNIPPETS]
    wv = DistributionalWordVectors.train(sentences, vector_size=8, min_count=1)
    assert "praxis" in wv
    neighbors = wv.most_similar("praxis", topn=3)
    assert len(neighbors) == 3

    out = tmp_path / "debate.vec"
    wv.save_word2vec_format(out)
    reloaded = load_vectors(out)
    assert "praxis" in reloaded
    assert abs(reloaded.similarity("praxis", "capitalism") - wv.similarity("praxis", "capitalism")) < 1e-4


def test_cluster_cards_and_cli_demo(capsys):
    labels, sim, terms = cluster_cards(DEMO_SNIPPETS, n_clusters=3)
    assert len(labels) == len(DEMO_SNIPPETS)
    assert sim.shape == (len(DEMO_SNIPPETS), len(DEMO_SNIPPETS))
    assert len(terms) == 3

    rc = main(["--demo"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "debate2vec Demo" in out
    assert "praxis" in out
