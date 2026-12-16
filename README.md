# Can AI understand the word "not"?

A small interactive demo: ask *"Who plays in the NBA but not for the Suns?"* and see how a database, an AI model, and our method each answer it.

## How to open it

It runs on your own computer. Nothing to sign up for.

### Windows

1. Install **Python** from https://www.python.org/downloads/ if you don't have it. While installing, tick **"Add python.exe to PATH"**.
2. **Download this repository** (on GitHub: green **Code** button, then **Download ZIP**).
3. **Unzip** it (right click the file, *Extract All*).
4. Open the folder and **double-click `start.bat`**.

A black window appears. The first time it takes a few minutes, because it installs what it needs. Then the demo opens in your browser by itself. Keep the black window open while you use it.

### Mac

1. Install **Python** from https://www.python.org/downloads/ if you don't have it.
2. **Download this repository** and unzip it.
3. Open **Terminal**, type `cd ` (with a space), drag the unzipped folder into the Terminal window, press Enter.
4. Paste this and press Enter:

```bash
python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt && python kg_demo/server.py --open
```

### If the browser doesn't open by itself

Go to http://localhost:8137

## What to look at

1. **How it works**: start here. Two minutes, one example, no technical knowledge needed.
2. **See and hide facts**: three cases (the method works, it backfires, it can't help) and nine more examples. You can change the facts and see the answers change.
3. **Ask a question**: type your own question with "but not" in it.

## Notes

- The data is NELL995 (BetaE split, Ren & Leskovec, 2020), a knowledge graph collected automatically from the web, so some facts are odd. "True" and "false" mean according to that dataset.
- The nine examples were picked by hand because they are easy to read. They are not a random sample. Scenarios 2 and 3 change the facts on purpose.
- Typed questions are read by simple word matching, not by a language model.
- The trained model is split into several `.part` files because of GitHub's file size limit. The demo joins them by itself on first start.
- `python kg_demo/check.py` checks that the demo reproduces the scores of the running example in the paper.
