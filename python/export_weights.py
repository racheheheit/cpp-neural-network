import torch
import numpy as np
from pathlib import Path
from model import MNISTModel
project_root = Path(__file__).resolve().parents[1]

model_path = project_root / "models/trained_weights/mnist_model.pth"

output_dir = project_root / "models/trained_weights"

model = MNISTModel()
model.load_state_dict(
    torch.load(model_path, map_location="cpu", weights_only = True)
)
model.eval()
state_dict = model.state_dict()
for name, tensor in state_dict.items():
    array = tensor.detach().cpu().numpy()
    output_path = output_dir / f"{name}.txt"
    np.savetxt(output_path, array.reshape(-1), fmt="%.9g")

    print(f"Exported {name}: {array.shape}")

print("\nWeight export completed!")