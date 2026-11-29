# Learned coin verifier (mlp.js)

Small neural net (MLP 69→64→32→7) that decides whether a circle candidate is a coin, used
when a photo is too busy for the colour-based detector (banknotes, piles).

Trained here without any external data:
1. `mktex.py` – 400 procedural backgrounds (wood, marble, fabric, grids, banknote-like
   patterns with text, rings and digits as hard negatives).
2. `../gen_synth.py` – 1,500 synthetic scenes with the coin cut-outs.
3. `runfeat.py` + `feat.js` – runs the app's own detector in candidate mode and saves features.
4. `train.py` – labels candidates against ground truth, trains the MLP, writes `mlp.json`
   (wrapped into `/mlp.js`).

## Boosted-tree model on real photos (gbt.js) — current default
`featreal.js` extracts candidates from the labelled real photos (`real_gt.json`, images in
`../real/`), `lopo2.py` evaluates leave-one-photo-out, `final_train.py` trains on everything
and writes `gbt.json` (wrapped into `/gbt.js`). Stage 1: coin or not + type; stage 2: type
again using the photo's other coins (relative size and colour).
Leave-one-photo-out on 7 photos / 200 coins (browser-style resize): recall 100%, precision 93%, type accuracy ~88%. Current scripts: real_train3.py, lopo3.py, final3.py (3 resize variants per photo).
