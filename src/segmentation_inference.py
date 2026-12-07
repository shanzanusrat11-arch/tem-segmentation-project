"""Batched segmentation inference."""
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

def predict_probabilities(model, images, device):
    model.eval()
    outputs = []
    with torch.no_grad():
        for (batch,) in DataLoader(TensorDataset(torch.from_numpy(images)), batch_size=8):
            outputs.append(torch.sigmoid(model(batch.to(device))).cpu().numpy())
    return np.concatenate(outputs)
