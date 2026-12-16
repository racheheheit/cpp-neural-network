#ifndef MATRIX_H
#define MATRIX_H

#include <vector>
#include <cstddef>

class Matrix {
public:
    size_t rows;
    size_t cols;

    // Contiguous row-major storage
    std::vector<float> data;

    // Constructor
    Matrix(size_t rows, size_t cols);

    // Element access
    float& operator()(size_t row, size_t col);
    const float& operator()(size_t row, size_t col) const;

    // Fill matrix with a value
    void fill(float value);
};

// Matrix multiplication implementations
Matrix multiplyNaive(const Matrix& A, const Matrix& B);

Matrix multiplyReordered(const Matrix& A, const Matrix& B);
Matrix multiplyBlocked(
    const Matrix& A,
    const Matrix& B,
    size_t blockSize
);

Matrix multiplyBlockedOMP(
    const Matrix& A,
    const Matrix& B,
    size_t blockSize
);

void addBias(Matrix& A, const std::vector<float>& bias);

void relu(Matrix& A);

#endif