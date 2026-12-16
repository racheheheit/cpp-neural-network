import numpy as np

# Load both implementations' outputs
pytorch = np.loadtxt("pytorch_logits_batch.txt")
cpp = np.loadtxt("cpp_logits.txt")

# Calculate numerical errors
errors = np.abs(pytorch - cpp)

mae = np.mean(errors)
max_error = np.max(errors)

# Compare predicted classes
pytorch_predictions = np.argmax(pytorch, axis=1)
cpp_predictions = np.argmax(cpp, axis=1)

agreement = np.mean(
    pytorch_predictions == cpp_predictions
) * 100

print("Numerical Validation Results")
print("----------------------------")
print("MAE:", mae)
print("Maximum Absolute Error:", max_error)
print("Prediction Agreement:", agreement, "%")
print("Images tested:", len(pytorch_predictions))