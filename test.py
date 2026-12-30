import torch

clip_embeddings = torch.load("weights/model/prompt.pt")
print(clip_embeddings.shape)
