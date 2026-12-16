#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include <array>
#include <string>
#include <vector>
#include "quantized_matrix.h"

#include "matrix.h"

enum class MatmulStrategy
{
    Naive,
    Reordered,
    Optimized,
    OptimizedOMP
};

class NeuralNetwork
{

private:
    // Layer 1: 784 -> 128
    Matrix W1;
    std::vector<float> b1;

    // Layer 2: 128 -> 64
    Matrix W2;
    std::vector<float> b2;

    // Layer 3: 64 -> 10
    Matrix W3;
    std::vector<float> b3;

    QuantizedMatrix QW1;
    QuantizedMatrix QW2;
    QuantizedMatrix QW3;

    bool quantizedReady = false;

public:
    NeuralNetwork();

    // Forward propagation with configurable multiplication
    Matrix forward(
        const Matrix &input,
        MatmulStrategy strategy = MatmulStrategy::Optimized,
        const std::array<size_t, 3> &blockSizes = {128, 64, 16});
    Matrix forwardINT8(const Matrix &input);
    std::vector<int> predict(const Matrix &input);

    void loadWeights(const std::string &directory);
};

#endif