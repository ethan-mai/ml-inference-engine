import json

import torch
from torch import fx, nn
from torch.fx.passes.shape_prop import ShapeProp

from mlp_model import MLP

FORMAT_VERSION = 1

SUPPORTED_OPS = {
    nn.Flatten: ["start_dim", "end_dim"],
    nn.Linear: [],
    nn.ReLU: [],
}

model = MLP()
model.load_state_dict(torch.load("mlp.pt", map_location="cpu", weights_only=True))
model.eval()

with open("weights_metadata.json") as f:
    weights_metadata = json.load(f)

# dummy batch passed through model
traced = fx.symbolic_trace(model)
ShapeProp(traced).propagate(torch.zeros(1, 1, 28, 28))

graph = {
    "format_version": FORMAT_VERSION,
    "inputs": [],
    "outputs": [],
    "tensors": {},
    "nodes": []
}

for node in traced.graph.nodes:
    input_names = [n.name for n in node.all_input_nodes]

    if node.op == "output":
        graph["outputs"] = input_names
        continue

    if node.op == "placeholder":
        graph["inputs"].append(node.name)
    elif node.op == "call_module":
        module = traced.get_submodule(node.target)
        if type(module) not in SUPPORTED_OPS:
            raise NotImplementedError(f"unsupported module {module} at '{node.target}'")

        weights = {param: f"{node.target}.{param}" for param, _ in module.named_parameters()}
        for weight_name in weights.values():
            if weight_name not in weights_metadata:
                raise KeyError(f"'{weight_name}' is missing from weights_metadata.json")

        graph["nodes"].append({
            "name": node.name,
            "op": type(module).__name__,
            "inputs": input_names,
            "outputs": [node.name],
            "weights": weights,
            "attributes": {attr: getattr(module, attr) for attr in SUPPORTED_OPS[type(module)]}
        })
    else:
        raise NotImplementedError(f"unsupported fx node '{node.name}' ({node.op}: {node.target})")

    # default dimension -1 for batch size determined at runtime
    tensor_meta = node.meta["tensor_meta"]
    graph["tensors"][node.name] = {
        "shape": [-1] + list(tensor_meta.shape[1:]),
        "dtype": str(tensor_meta.dtype).removeprefix("torch.")
    }

with open("graph.json", "w") as f:
    json.dump(graph, f, indent=2)
