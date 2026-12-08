from math import sqrt

import torch
from pathlib import Path


def load_composite_axis(path: str, model_name: str) -> torch.Tensor:
    if "qwen" in model_name.lower():
        delta_pc1 = -0.047
        delta_pc2 = -0.152

        pc1 = "(HC-HA)-->(LC-LA).pt"
        pc2 = "(HC-LA)-->(LC-HA).pt"
    elif "llama" in model_name.lower():
        delta_pc1 = -0.162
        delta_pc2 = -0.054

        pc1 = "(HC-HA)-->(LC-LA).pt"
        pc2 = "(LC-HA)-->(HC-LA).pt"
    else:
        raise ValueError("Invalid model name.")
    
    norm = sqrt(delta_pc1**2 + delta_pc2**2)

    w1 = delta_pc1 / norm
    w2 = delta_pc2 / norm

    v_pc1 = torch.load(Path(path) / pc1, map_location="cpu", weights_only=False)
    v_pc2 = torch.load(Path(path) / pc2, map_location="cpu", weights_only=False)

    if "qwen" in model_name.lower():
        axis = w1 * v_pc1 + w2 * v_pc2
    else:
        axis = w1 * v_pc1 - w2 * v_pc2
    
    return axis
    