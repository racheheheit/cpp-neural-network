import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from model import MNISTModel

# Locate project and C++ extension
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "build"))

import mnist_cpp


# 1. Load training dataset
dataset = mnist_cpp.MNISTDataset()

dataset.load_images(
    str(project_root / "data/MNIST/raw/train-images-idx3-ubyte")
)

dataset.load_labels(
    str(project_root / "data/MNIST/raw/train-labels-idx1-ubyte")
)


# 2. Initialise model, loss and optimizer
model = MNISTModel()

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# 3. Training configuration
batch_size = 64
epochs = 5

model.train()

for epoch in range(epochs):

    indices = dataset.shuffle_data()

    total_loss = 0.0
    correct = 0
    total = 0

    num_batches = (dataset.num_images + batch_size - 1) // batch_size

    # 4. Training loop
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

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Metrics
        total_loss += loss.item() * current_batch_size

        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()
        total += current_batch_size

    average_loss = total_loss / total
    accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: {average_loss:.4f} "
        f"Accuracy: {accuracy:.2f}%"
    )


# 5. Save trained model
model_path = project_root / "models/trained_weights"
model_path.mkdir(parents=True, exist_ok=True)

torch.save(
    model.state_dict(),
    model_path / "mnist_model.pth"
)

print("\nTraining complete!")
print("Model saved successfully.")