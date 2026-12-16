#ifndef MNIST_LOADER_H
#define MNIST_LOADER_H

#include <iostream>
#include <vector>
#include <filesystem>
#include <cstdint>
#include <cstddef>

uint32_t readBigEndian(
    const std::vector<std::byte>& buffer,
    size_t offset
);

std::vector<std::byte> openimages(
    const std::filesystem::path& filepath
);

struct Batch {
    std::vector<float> images;
    std::vector<uint8_t> labels;
    size_t size;
};

struct MNISTDataset {

    std::vector<float> images;
    std::vector<uint8_t> labels;

    uint32_t numLabels = 0;
    uint32_t numImages = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;

    void loadImages(const std::filesystem::path& filepath);

    void loadLabels(const std::filesystem::path& filepath);

    std::vector<float> getImage(size_t index) const;

    uint8_t getLabel(size_t index) const;

    std::vector<size_t> shuffleData() const;

    Batch createBatch(
        const std::vector<size_t>& indices,
        size_t start,
        size_t batchSize
    ) const;
};

#endif