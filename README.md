# Caught Slacking: logistic regression

Predicts unfocused seconds from the CLIP embeddings with a logistic regression,
then joins runs of high-chance seconds into stretches.

Run: `python predict.py` (needs `train/` and `test/` next to it).

Optional training acceleration: install Accelerate with `uv sync --extra acceleration`.
When available, the CNN adapter uses mixed precision on CUDA and Accelerate's
prepared training loop. For multi-GPU training, launch with
`uv run --extra acceleration accelerate launch train.py` (or replace
`train.py` with `main.py` for out-of-fold evaluation). Without Accelerate, the
existing PyTorch device selection is used.