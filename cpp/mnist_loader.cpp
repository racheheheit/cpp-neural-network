#include "mnist_loader.h"

#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <random>
#include <numeric>

using namespace std;

uint32_t readBigEndian(
    const vector<byte>& buffer,
    size_t offset
) {
    if (offset + 4 > buffer.size())
        throw runtime_error("Invalid buffer offset");

    uint32_t value = 0;

    for (int i = 0; i < 4; i++) {
        value = (value << 8) |
                to_integer<uint8_t>(buffer[offset + i]);
    }

    return value;
}

vector<byte> openimages(const filesystem::path& filepath) {

    ifstream file(filepath, ios::binary);

    if (!file)
        throw runtime_error("Failed to open the file");

    const auto size = filesystem::file_size(filepath);

    vector<byte> buffer(size);

    if (!file.read(
        reinterpret_cast<char*>(buffer.data()),
        static_cast<streamsize>(size)
    )) {
        throw runtime_error("Failed to read file");
    }

    return buffer;
}

void MNISTDataset::loadImages(const filesystem::path& filepath) {

    auto buffer = openimages(filepath);

    uint32_t magic = readBigEndian(buffer, 0);

    if (magic != 2051)
        throw runtime_error("Invalid MNIST image file");

    numImages = readBigEndian(buffer, 4);
    rows = readBigEndian(buffer, 8);
    cols = readBigEndian(buffer, 12);

    size_t totalPixels =
        static_cast<size_t>(numImages) * rows * cols;

    if (buffer.size() != 16 + totalPixels)
        throw runtime_error("Invalid MNIST image data size");

    images.resize(totalPixels);

    for (size_t i = 0; i < totalPixels; i++) {

        uint8_t pixel =
            to_integer<uint8_t>(buffer[16 + i]);

        images[i] = pixel / 255.0f;
    }
}

void MNISTDataset::loadLabels(const filesystem::path& filepath) {

    auto buffer = openimages(filepath);

    uint32_t magic = readBigEndian(buffer, 0);

    if (magic != 2049)
        throw runtime_error("Invalid MNIST label file");

    numLabels = readBigEndian(buffer, 4);

    if (numLabels != numImages)
        throw runtime_error("Image-label count mismatch");

    if (buffer.size() != 8 + numLabels)
        throw runtime_error("Invalid label file size");

    labels.resize(numLabels);

    for (size_t i = 0; i < numLabels; i++) {

        labels[i] = to_integer<uint8_t>(buffer[8 + i]);

        if (labels[i] > 9)
            throw runtime_error("Invalid MNIST label");
    }
}

vector<float> MNISTDataset::getImage(size_t index) const {

    if (index >= numImages)
        throw out_of_range("Invalid image index");

    size_t imageSize = rows * cols;
    size_t start = index * imageSize;

    return vector<float>(
        images.begin() + start,
        images.begin() + start + imageSize
    );
}

uint8_t MNISTDataset::getLabel(size_t index) const {

    if (index >= numLabels)
        throw out_of_range("Invalid label index");

    return labels[index];
}

vector<size_t> MNISTDataset::shuffleData() const {

    vector<size_t> indices(numImages);

    iota(indices.begin(), indices.end(), 0);

    random_device rd;
    mt19937 rng(rd());

    shuffle(indices.begin(), indices.end(), rng);

    return indices;
}

Batch MNISTDataset::createBatch(
    const vector<size_t>& indices,
    size_t start,
    size_t batchSize
) const {

    if (start >= indices.size() || batchSize == 0)
        throw out_of_range("Invalid batch range");

    size_t end = min(start + batchSize, indices.size());

    Batch batch;
    batch.size = end - start;

    size_t imageSize = rows * cols;

    batch.images.reserve(batch.size * imageSize);
    batch.labels.reserve(batch.size);

    for (size_t i = start; i < end; i++) {

        size_t idx = indices[i];

        size_t imageStart = idx * imageSize;

        batch.images.insert(
            batch.images.end(),
            images.begin() + imageStart,
            images.begin() + imageStart + imageSize
        );

        batch.labels.push_back(labels[idx]);
    }

    return batch;
}