#include "matrix.h"

#include <stdexcept>
#include <algorithm>
#include <omp.h>


// Constructor
Matrix::Matrix(size_t rows, size_t cols)
    : rows(rows),
      cols(cols),
      data(rows * cols, 0.0f) {}


// Element access
float& Matrix::operator()(size_t row, size_t col) {

    if (row >= rows || col >= cols) {
        throw std::out_of_range("Matrix index out of range");
    }

    return data[row * cols + col];
}


// Const element access
const float& Matrix::operator()(size_t row, size_t col) const {

    if (row >= rows || col >= cols) {
        throw std::out_of_range("Matrix index out of range");
    }

    return data[row * cols + col];
}


// Fill matrix
void Matrix::fill(float value) {

    std::fill(data.begin(), data.end(), value);
}


void addBias(Matrix& A, const std::vector<float>& bias) {

    if (A.cols != bias.size()) {
        throw std::invalid_argument(
            "Bias dimensions do not match matrix columns"
        );
    }

    for (size_t i = 0; i < A.rows; i++) {

        for (size_t j = 0; j < A.cols; j++) {

            A(i, j) += bias[j];

        }
    }
}

void relu(Matrix& A) {

    for (size_t i = 0; i < A.data.size(); i++) {

        A.data[i] = std::max(0.0f, A.data[i]);

    }
}

// Naive matrix multiplication
Matrix multiplyNaive(const Matrix& A, const Matrix& B) {

    if (A.cols != B.rows) {
        throw std::invalid_argument(
            "Incompatible matrix dimensions"
        );
    }

    Matrix C(A.rows, B.cols);

    for (size_t i = 0; i < A.rows; i++) {

        for (size_t j = 0; j < B.cols; j++) {

            for (size_t k = 0; k < A.cols; k++) {

                C(i, j) += A(i, k) * B(k, j);
            }
        }
    }

    return C;
}

// Loop-reordered matrix multiplication
Matrix multiplyReordered(const Matrix& A, const Matrix& B) {

    if (A.cols != B.rows) {
        throw std::invalid_argument("Incompatible matrix dimensions");
    }

    Matrix C(A.rows, B.cols);

    for (size_t i = 0; i < A.rows; i++) {

        for (size_t k = 0; k < A.cols; k++) {

            float a = A(i, k);

            for (size_t j = 0; j < B.cols; j++) {

                C(i, j) += a * B(k, j);
            }
        }
    }

    return C;
}

// Cache-blocked matrix multiplication
Matrix multiplyBlocked(
    const Matrix& A,
    const Matrix& B,
    size_t blockSize
) {

    if (A.cols != B.rows) {
        throw std::invalid_argument(
            "Incompatible matrix dimensions"
        );
    }

    if (blockSize == 0) {
        throw std::invalid_argument(
            "Block size cannot be zero"
        );
    }

    Matrix C(A.rows, B.cols);

    for (size_t ii = 0; ii < A.rows; ii += blockSize) {

        for (size_t kk = 0; kk < A.cols; kk += blockSize) {

            for (size_t jj = 0; jj < B.cols; jj += blockSize) {

                size_t iEnd = std::min(ii + blockSize, A.rows);
                size_t kEnd = std::min(kk + blockSize, A.cols);
                size_t jEnd = std::min(jj + blockSize, B.cols);

                for (size_t i = ii; i < iEnd; i++) {

                    for (size_t k = kk; k < kEnd; k++) {

                        float a = A(i, k);

                        for (size_t j = jj; j < jEnd; j++) {

                            C(i, j) += a * B(k, j);
                        }
                    }
                }
            }
        }
    }

    return C;
}


Matrix multiplyBlockedOMP(
    const Matrix& A,
    const Matrix& B,
    size_t blockSize
) {
    if (A.cols != B.rows) {
        throw std::invalid_argument("Incompatible matrix dimensions");
    }

    if (blockSize == 0) {
        throw std::invalid_argument("Block size cannot be zero");
    }

    Matrix C(A.rows, B.cols);

    #pragma omp parallel for schedule(static)
    for (size_t ii = 0; ii < A.rows; ii += blockSize) {

        for (size_t kk = 0; kk < A.cols; kk += blockSize) {

            for (size_t jj = 0; jj < B.cols; jj += blockSize) {

                size_t iEnd = std::min(ii + blockSize, A.rows);
                size_t kEnd = std::min(kk + blockSize, A.cols);
                size_t jEnd = std::min(jj + blockSize, B.cols);

                for (size_t i = ii; i < iEnd; i++) {

                    for (size_t k = kk; k < kEnd; k++) {

                        float a = A(i, k);

                        for (size_t j = jj; j < jEnd; j++) {
                            C(i, j) += a * B(k, j);
                        }
                    }
                }
            }
        }
    }

    return C;
}