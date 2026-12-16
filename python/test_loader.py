import sys
from pathlib import Path
import numpy as np
import torch

# Locate the compiled C++ extension
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "build"))

import mnist_cpp

# Create the C++ dataset object
dataset = mnist_cpp.MNISTDataset()

# Load MNIST using C++
dataset.load_images(
    str(project_root / "data/MNIST/raw/train-images-idx3-ubyte")
)

dataset.load_labels(
    str(project_root / "data/MNIST/raw/train-labels-idx1-ubyte")
)

print("Images:", dataset.num_images)
print("Labels:", dataset.num_labels)

# Shuffle and create a batch
indices = dataset.shuffle_data()
batch = dataset.create_batch(indices, 0, 64)

print("Batch size:", batch.size)
print("Total pixels:", len(batch.images))
print("Labels in batch:", len(batch.labels))
print("First label:", batch.labels[0])

# Convert C++ vectors into NumPy arrays
images_np = np.array(batch.images, dtype=np.float32)
labels_np = np.array(batch.labels, dtype=np.int64)

# Reshape images: 64 images × 784 pixels
images_np = images_np.reshape(batch.size, 784)

# Convert NumPy arrays into PyTorch tensors
images_tensor = torch.from_numpy(images_np)
labels_tensor = torch.from_numpy(labels_np)

print("\n--- PyTorch Tensor Information ---")
print("Images shape:", images_tensor.shape)
print("Labels shape:", labels_tensor.shape)
print("Images dtype:", images_tensor.dtype)
print("Labels dtype:", labels_tensor.dtype)