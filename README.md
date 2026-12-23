# Caught Slacking: logistic regression

Predicts unfocused seconds from the CLIP embeddings with a logistic regression,
then joins runs of high-chance seconds into stretches.

Run: `python predict.py` (needs `train/` and `test/` next to it).