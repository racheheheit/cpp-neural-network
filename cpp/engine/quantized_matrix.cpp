#include "quantized_matrix.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstdint>


QuantizedMatrix::QuantizedMatrix(size_t rows, size_t cols)
    : rows(rows),
      cols(cols),
      data(rows * cols, 0),
      scales(cols, 1.0f)
{
}


// ========================================
// WEIGHT QUANTIZATION
// ========================================

QuantizedMatrix quantizeWeights(const Matrix& weights)
{
    QuantizedMatrix quantized(
        weights.rows,
        weights.cols
    );

    // Quantize each output channel independently
    for (size_t j = 0; j < weights.cols; j++)
    {
        float maxAbs = 0.0f;

        // Find maximum absolute weight
        for (size_t i = 0; i < weights.rows; i++)
        {
            float value = weights(i, j);

            if (!std::isfinite(value))
            {
                throw std::invalid_argument(
                    "Weights contain non-finite values"
                );
            }

            maxAbs = std::max(maxAbs, std::abs(value));
        }

        // Calculate scale
        float scale = (maxAbs == 0.0f)
            ? 1.0f
            : maxAbs / 127.0f;

        quantized.scales[j] = scale;

        // Convert FP32 -> INT8
        for (size_t i = 0; i < weights.rows; i++)
        {
            int value = static_cast<int>(
                std::round(weights(i, j) / scale)
            );

            value = std::max(-127, std::min(127, value));

            quantized.data[i * weights.cols + j] =
                static_cast<int8_t>(value);
        }
    }

    return quantized;
}


// ========================================
// INT8 MATRIX MULTIPLICATION
// ========================================

Matrix multiplyINT8(
    const Matrix& A,
    const QuantizedMatrix& B
)
{
    if (A.cols != B.rows)
    {
        throw std::invalid_argument(
            "Incompatible matrix dimensions"
        );
    }

    if (B.scales.size() != B.cols ||
        B.data.size() != B.rows * B.cols)
    {
        throw std::invalid_argument(
            "Invalid quantized matrix"
        );
    }

    Matrix C(A.rows, B.cols);

    // ------------------------------------
    // 1. Find activation scaling factor
    // ------------------------------------

    float maxAbs = 0.0f;

    for (float value : A.data)
    {
        if (!std::isfinite(value))
        {
            throw std::invalid_argument(
                "Input contains non-finite values"
            );
        }

        maxAbs = std::max(maxAbs, std::abs(value));
    }

    float inputScale = (maxAbs == 0.0f)
        ? 1.0f
        : maxAbs / 127.0f;


    // ------------------------------------
    // 2. Quantize activations
    // ------------------------------------

    std::vector<int8_t> quantizedInput(A.data.size());

    for (size_t i = 0; i < A.data.size(); i++)
    {
        int value = static_cast<int>(
            std::round(A.data[i] / inputScale)
        );

        value = std::max(-127, std::min(127, value));

        quantizedInput[i] = static_cast<int8_t>(value);
    }


    // ------------------------------------
    // 3. INT8 x INT8 multiplication
    // ------------------------------------

    for (size_t i = 0; i < A.rows; i++)
    {
        for (size_t j = 0; j < B.cols; j++)
        {
            int32_t accumulator = 0;

            for (size_t k = 0; k < A.cols; k++)
            {
                int32_t a =
                    quantizedInput[i * A.cols + k];

                int32_t b =
                    B.data[k * B.cols + j];

                accumulator += a * b;
            }

            // --------------------------------
            // 4. Dequantize INT32 -> FP32
            // --------------------------------

            C(i, j) =
                static_cast<float>(accumulator)
                * inputScale
                * B.scales[j];
        }
    }

    return C;
}