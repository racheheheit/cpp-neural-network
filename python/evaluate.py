import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from model import MNISTModel

# Project paths
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "build"))

import mnist_cpp


# 1. Load test dataset using C++
dataset = mnist_cpp.MNISTDataset()

dataset.load_images(
    str(project_root / "data/MNIST/raw/t10k-images-idx3-ubyte")
)

dataset.load_labels(
    str(project_root / "data/MNIST/raw/t10k-labels-idx1-ubyte")
)


# 2. Load trained model
model = MNISTModel()

model_path = project_root / "models/trained_weights/mnist_model.pth"

model.load_state_dict(
    torch.load(model_path, map_location="cpu", weights_only=True)
)

model.eval()


# 3. Evaluation configuration
criterion = nn.CrossEntropyLoss()
batch_size = 64

indices = list(range(dataset.num_images))

total_loss = 0.0
correct = 0
total = 0

num_batches = (dataset.num_images + batch_size - 1) // batch_size


# 4. Evaluate
with torch.no_grad():

    for i in range(num_batches):

        start = i * batch_size

        current_batch_size = min(
            batch_size,
            dataset.num_images - start
        )

        batch = dataset.create_batch(
            indices,
            start,
            current_batch_size
        )

        images_np = np.array(
            batch.images, dtype=np.float32
        ).reshape(current_batch_size, 784)

        labels_np = np.array(
            batch.labels, dtype=np.int64
        )

        images = torch.from_numpy(images_np)
        labels = torch.from_numpy(labels_np)

        outputs = model(images)

        loss = criterion(outputs, labels)

        predictions = torch.argmax(outputs, dim=1)

        total_loss += loss.item() * current_batch_size
        correct += (predictions == labels).sum().item()
        total += current_batch_size


# 5. Results
average_loss = total_loss / total
accuracy = 100 * correct / total

print("\n--- MNIST Test Results ---")
print("Test samples:", total)
print(f"Test Loss: {average_loss:.4f}")
print(f"Test Accuracy: {accuracy:.2f}%")