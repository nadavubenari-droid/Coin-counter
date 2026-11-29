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
