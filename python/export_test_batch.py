import sys
import os

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../build"))
)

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

# Load test dataset
dataset = mnist_cpp.MNISTDataset()
dataset.load_images("data/MNIST/raw/t10k-images-idx3-ubyte")
dataset.load_labels("data/MNIST/raw/t10k-labels-idx1-ubyte")

# Select first 10000 images
batch_size = 10000
images = []

for i in range(batch_size):
    images.append(dataset.get_image(i))

images = np.array(images, dtype=np.float32)

# PyTorch inference
input_tensor = torch.from_numpy(images)

with torch.no_grad():
    logits = model(input_tensor)

# Save inputs and reference logits
np.savetxt("test_input_batch.txt", images.flatten(), fmt="%.9g")
np.savetxt("pytorch_logits_batch.txt", logits.numpy(), fmt="%.9g")

print("Images exported:", len(images))
print("Input shape:", images.shape)
print("Logits shape:", logits.shape)
print("PyTorch predictions:", logits.argmax(dim=1).numpy())
print("Actual labels:", [dataset.get_label(i) for i in range(batch_size)])
print("\nReference files generated successfully!")