import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../build")))
import torch
import numpy as np
from model import MNISTModel
import mnist_cpp

# Load trained model
model = MNISTModel()
model.load_state_dict(
    torch.load(
        "models/trained_weights/mnist_model.pth",
        map_location="cpu",
        weights_only=True
    )
)
model.eval()

# Load test dataset using our C++ loader
dataset = mnist_cpp.MNISTDataset()
dataset.load_images("data/MNIST/raw/t10k-images-idx3-ubyte")
dataset.load_labels("data/MNIST/raw/t10k-labels-idx1-ubyte")

# Select one test image
image = np.array(dataset.get_image(0), dtype=np.float32)
label = dataset.get_label(0)

# PyTorch inference
input_tensor = torch.tensor(image).reshape(1, 784)

with torch.no_grad():
    logits = model(input_tensor)

print("Actual label:", label)
print("PyTorch logits:")
print(logits.numpy().flatten())

print("PyTorch prediction:", logits.argmax(dim=1).item())

# Save input for C++
np.savetxt("test_input.txt", image, fmt="%.9g")
np.savetxt("pytorch_logits.txt", logits.numpy().flatten(), fmt="%.9g")