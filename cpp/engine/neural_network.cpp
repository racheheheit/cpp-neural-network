#include "neural_network.h"
#include <stdexcept>
#include <algorithm>
#include <fstream>
#include <string>

std::vector<float> loadVector(
    const std::string& filepath,
    size_t expectedSize
) {
    std::ifstream file(filepath);

    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filepath);
    }

    std::vector<float> values;
    float value;

    while (file >> value) {
        values.push_back(value);
    }

    if (!file.eof()) {
        throw std::runtime_error("Invalid data in file: " + filepath);
    }

    if (values.size() != expectedSize) {
        throw std::runtime_error("Unexpected parameter count: " + filepath);
    }

    return values;
}
// Constructor
NeuralNetwork::NeuralNetwork()
    : W1(784, 128),
      b1(128, 0.0f),
      W2(128, 64),
      b2(64, 0.0f),
      W3(64, 10),
      b3(10, 0.0f) {}


// Forward propagation
Matrix NeuralNetwork::forward(const Matrix& input) {

    if (input.cols != 784) {
        throw std::invalid_argument(
            "Input must contain 784 features per image"
        );
    }

    // Layer 1: 784 -> 128
    Matrix z1 = multiplyBlocked(input, W1, 32);

    addBias(z1, b1);

    relu(z1);


    // Layer 2: 128 -> 64
    Matrix z2 = multiplyBlocked(z1, W2, 32);

    addBias(z2, b2);

    relu(z2);


    // Layer 3: 64 -> 10
    Matrix z3 = multiplyBlocked(z2, W3, 32);

    addBias(z3, b3);

    // Output raw logits
    return z3;
}

void NeuralNetwork::loadWeights(const std::string& directory) {

    // Layer 1
    auto w1 = loadVector(
        directory + "/network.0.weight.txt",
        128 * 784
    );

    b1 = loadVector(
        directory + "/network.0.bias.txt",
        128
    );

    // Transpose PyTorch weights: 128x784 -> 784x128
    for (size_t i = 0; i < 128; i++) {
        for (size_t j = 0; j < 784; j++) {
            W1(j, i) = w1[i * 784 + j];
        }
    }


    // Layer 2
    auto w2 = loadVector(
        directory + "/network.2.weight.txt",
        64 * 128
    );

    b2 = loadVector(
        directory + "/network.2.bias.txt",
        64
    );

    // Transpose: 64x128 -> 128x64
    for (size_t i = 0; i < 64; i++) {
        for (size_t j = 0; j < 128; j++) {
            W2(j, i) = w2[i * 128 + j];
        }
    }


    // Layer 3
    auto w3 = loadVector(
        directory + "/network.4.weight.txt",
        10 * 64
    );

    b3 = loadVector(
        directory + "/network.4.bias.txt",
        10
    );

    // Transpose: 10x64 -> 64x10
    for (size_t i = 0; i < 10; i++) {
        for (size_t j = 0; j < 64; j++) {
            W3(j, i) = w3[i * 64 + j];
        }
    }
}
// Prediction
std::vector<int> NeuralNetwork::predict(const Matrix& input) {

    Matrix output = forward(input);

    std::vector<int> predictions;

    for (size_t i = 0; i < output.rows; i++) {

        int bestClass = 0;

        for (size_t j = 1; j < output.cols; j++) {

            if (output(i, j) > output(i, bestClass)) {
                bestClass = static_cast<int>(j);
            }
        }

        predictions.push_back(bestClass);
    }

    return predictions;
}