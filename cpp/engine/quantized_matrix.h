#ifndef QUANTIZED_MATRIX_H
#define QUANTIZED_MATRIX_H

#include "matrix.h"

#include <vector>
#include <cstdint>
#include <cstddef>

struct QuantizedMatrix {
    size_t rows;
    size_t cols;

    // INT8 weight storage
    std::vector<int8_t> data;

    // One scaling factor per output channel
    std::vector<float> scales;

    QuantizedMatrix(size_t rows, size_t cols);
};


// Convert FP32 weights into INT8
QuantizedMatrix quantizeWeights(const Matrix& weights);


// INT8 multiplication with INT32 accumulation
// Returns FP32 output after dequantization
Matrix multiplyINT8(
    const Matrix& A,
    const QuantizedMatrix& B
);

#endif