# Can AI understand the word "not"?

An interactive demo of negation in neural query answering over an incomplete knowledge graph.

Ask a question such as *"Who plays in the NBA but not for the Suns?"* and compare how three approaches answer it:

- **A normal database** (SPARQL with `FILTER NOT EXISTS`): if a fact is not written down, it is false.
- **A neural reasoner** (ComplEx with calibrated scores): if a fact is not written down, it guesses.
- **Evidence-conditioned negation** (the proposed fix): if a fact is not written down and the model suspects it is true, it is careful.

Everything runs locally, on a CPU. No GPU, no API key, no internet connection needed after installation.

## Run it

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt
python kg_demo/server.py --open
```

Then open http://localhost:8137 if it does not open by itself. On Windows you can also double-click `start.bat` after installing the requirements.

The first start takes a little longer, because the trained model is assembled from the parts in `kg_neg/model_parts/` (GitHub does not accept files of that size in one piece).

## What to try

1. **How it works**: a two-minute explanation on one example, with a small database you can add rows to and remove rows from.
2. **See and hide facts**: three cases (the fix works, the fix backfires, the fix cannot help), nine examples from the test split, and an editable graph where you can add your own nodes and facts.
3. **Ask a question**: type a question with "but not" in it.

## Notes

- The graph is NELL995 in the BetaE split (Ren & Leskovec, 2020). "True" and "false" mean according to that dataset. Facts in the training and validation splits are what the database stores; facts in the test split are true but hidden.
- The nine examples were picked by hand because they are easy to read. They illustrate the behaviour and are not a random sample. Scenarios 2 and 3 change the facts on purpose.
- Typed questions are read by simple local word matching, not by a language model, so they work best for things that exist in NELL995 (sports, food, animals, clothes, companies, places).
- `python kg_demo/check.py` checks that the demo reproduces the scores of the running example in the paper.

## Contents

| folder | what it is |
|---|---|
| `kg_demo/` | the web page and the small local server behind it |
| `kg_neg/` | the scoring code from the experiments, the trained ComplEx model (in parts) and the calibration parameters |
| `kg_data/NELL-betae/` | the files of the BetaE NELL995 dataset that the demo reads |
