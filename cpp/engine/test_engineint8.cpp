#include "neural_network.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <cstdint>
#include <string>

// Load exported test images
std::vector<float> loadFloatFile(
    const std::string& path,
    size_t count
) {
    std::ifstream file(path);

    if (!file)
        throw std::runtime_error("Cannot open " + path);

    std::vector<float> values(count);

    for (float& value : values) {
        if (!(file >> value))
            throw std::runtime_error("Invalid float data: " + path);
    }

    return values;
}


// Load original MNIST binary labels
std::vector<int> loadMNISTLabels(const std::string& path) {

    std::ifstream file(path, std::ios::binary);

    if (!file)
        throw std::runtime_error("Cannot open " + path);

    uint32_t magic, count;

    file.read(reinterpret_cast<char*>(&magic), 4);
    file.read(reinterpret_cast<char*>(&count), 4);

    if (!file)
        throw std::runtime_error("Cannot read MNIST header");

    magic = __builtin_bswap32(magic);
    count = __builtin_bswap32(count);

    if (magic != 2049 || count != 10000)
        throw std::runtime_error("Invalid MNIST label file");

    std::vector<int> labels(count);

    for (uint32_t i = 0; i < count; i++) {

        unsigned char label;

        file.read(reinterpret_cast<char*>(&label), 1);

        if (!file)
            throw std::runtime_error("Error reading labels");

        labels[i] = static_cast<int>(label);
    }

    return labels;
}


int main() {

    const size_t NUM_IMAGES = 10000;

    NeuralNetwork network;

    network.loadWeights("models/trained_weights");

    // Load test dataset
    std::vector<float> images = loadFloatFile(
        "test_input_batch.txt",
        NUM_IMAGES * 784
    );

    std::vector<int> labels = loadMNISTLabels(
        "data/MNIST/raw/t10k-labels-idx1-ubyte"
    );

    Matrix input(NUM_IMAGES, 784);
    input.data = images;

    std::cout << "\nRunning FP32 inference...\n";

    Matrix fp32 = network.forward(input);

    std::cout << "Running INT8 inference...\n";

    Matrix int8 = network.forwardINT8(input);


    // Evaluation metrics
    int fp32Correct = 0;
    int int8Correct = 0;
    int agreement = 0;

    double totalError = 0.0;
    float maxError = 0.0f;


    for (size_t i = 0; i < NUM_IMAGES; i++) {

        int fp32Pred = 0;
        int int8Pred = 0;

        for (size_t j = 1; j < 10; j++) {

            if (fp32(i, j) > fp32(i, fp32Pred))
                fp32Pred = static_cast<int>(j);

            if (int8(i, j) > int8(i, int8Pred))
                int8Pred = static_cast<int>(j);
        }

        if (fp32Pred == labels[i])
            fp32Correct++;

        if (int8Pred == labels[i])
            int8Correct++;

        if (fp32Pred == int8Pred)
            agreement++;

        for (size_t j = 0; j < 10; j++) {

            float error = std::abs(
                fp32(i, j) - int8(i, j)
            );

            totalError += error;
            maxError = std::max(maxError, error);
        }
    }


    // Accuracy comparison
    std::cout << "\n========== INT8 VALIDATION ==========\n";

    std::cout << "Test Images: "
              << NUM_IMAGES << "\n";

    std::cout << "FP32 Accuracy: "
              << fp32Correct / 100.0 << "%\n";

    std::cout << "INT8 Accuracy: "
              << int8Correct / 100.0 << "%\n";

    std::cout << "Prediction Agreement: "
              << agreement / 100.0 << "%\n";

    std::cout << "Mean Absolute Error: "
              << totalError / (NUM_IMAGES * 10) << "\n";

    std::cout << "Maximum Absolute Error: "
              << maxError << "\n";


    // Weight memory comparison
    size_t totalWeights =
        784 * 128 + 128 * 64 + 64 * 10;

    size_t fp32Bytes =
        totalWeights * sizeof(float);

    size_t int8Bytes =
        totalWeights * sizeof(int8_t)
        + (128 + 64 + 10) * sizeof(float);


    std::cout << "\n========== MEMORY COMPARISON ==========\n";

    std::cout << "FP32 Weight Memory: "
              << fp32Bytes / 1024.0 << " KB\n";

    std::cout << "INT8 Weight Memory: "
              << int8Bytes / 1024.0 << " KB\n";

    std::cout << "Memory Reduction: "
              << (1.0 - static_cast<double>(int8Bytes) / fp32Bytes) * 100
              << "%\n";


    std::cout << "\nValidation completed successfully!\n";

    return 0;
}