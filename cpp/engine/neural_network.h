#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H
#include <string>
#include "matrix.h"
#include <vector>

class NeuralNetwork {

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

public:

    NeuralNetwork();

    // Forward propagation
    Matrix forward(const Matrix& input);

    // Predict digit for each input image
    std::vector<int> predict(const Matrix& input);

    void loadWeights(const std::string& directory);
};



#endif