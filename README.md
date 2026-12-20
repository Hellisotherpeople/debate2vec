# debate2vec
Word-vectors created from a large corpus of competitive debate evidence, plus data extraction, clustering, and vector query scripts.

You can play with these word-vectors in your browser here: https://huggingface.co/Hellisotherpeople/debate2vec

## Quick Start (`uvx`)

Run the self-contained word-vector + card-clustering demo in one command:

```bash
uvx --from git+https://github.com/Hellisotherpeople/debate2vec debate2vec --demo
```

Extract normalized debate cards, train new vectors, or query a saved `.vec` / gensim model:

```bash
# Query specific terms in demo mode
uvx --from git+https://github.com/Hellisotherpeople/debate2vec debate2vec --demo --word praxis --word hegemony

# Train vectors on your own text corpus (uses gensim 4 FastText if installed, or SVD fallback)
uvx --from git+https://github.com/Hellisotherpeople/debate2vec debate2vec --train debate2vec.txt --output debate2vec.vec

# Query nearest neighbors from a saved word2vec/FastText vector file
uvx --from git+https://github.com/Hellisotherpeople/debate2vec debate2vec --model debate2vec.vec --word praxis --top-k 15
```

## Download Link
GitHub won't store large model binaries directly in the repo:
* [FastText Vectors Here](https://drive.google.com/file/d/1m-CwPcaIUun4qvg69Hx2gom9dMScuQwS/view?usp=sharing) (~260 MB)

## About

Created from all publicly available Cross Examination competitive debate evidence posted by the community on [Open Evidence](https://openev.debatecoaches.org/) (2013–2020).

Search through the original evidence by going to [debate.cards](http://debate.cards/).

Stats about this corpus:
* 222,485 unique documents larger than 200 words (DebateSum plus additional debate docs that weren't well-formed enough for inclusion into DebateSum)
* 107,555 unique words (showing up more than 10 times in the corpus)
* 101 million total words

Stats about debate2vec vectors:
* 300 dimensions, minimum number of appearances of a word was 10, trained for 100 epochs with lr set to 0.10 using FastText
* lowercased
* No subword information

The corpus includes the following topics:
* 2013–2014 Cuba/Mexico/Venezuela Economic Engagement
* 2014–2015 Oceans
* 2015–2016 Domestic Surveillance
* 2016–2017 China
* 2017–2018 Education
* 2018–2019 Immigration
* 2019–2020 Reducing Arms Sales

Other topics that this word vector model handles especially well:
* Philosophy (especially Left-Wing / Post-modernist)
* Law
* Government
* Politics

## Local Development

```bash
uv run pytest
uv run debate2vec --demo
```

## Screenshots
![](https://github.com/Hellisotherpeople/debate2vec/blob/master/debate2vec.jpg)
![](https://github.com/Hellisotherpeople/debate2vec/blob/master/debate2vec2.jpg)
![](https://github.com/Hellisotherpeople/debate2vec/blob/master/debate2vec3.jpg)
