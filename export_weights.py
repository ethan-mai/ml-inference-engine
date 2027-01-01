import torch
import json

state_dict = torch.load("mlp.pt", map_location="cpu", weights_only=True)
metadata = {}
offset = 0

with open("weights.bin", "wb") as f:
    for name, tensor in state_dict.items():
        weights = tensor.detach().cpu().contiguous().numpy()
        weight_bytes = weights.tobytes()
        f.write(weight_bytes)

        metadata[name] = {
            "shape" : list(tensor.shape),
            "dtype" : str(weights.dtype),
            "byte_offset" : offset,
            "num_bytes" : len(weight_bytes)
        }

        offset += len(weight_bytes)

with open("weights_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)



