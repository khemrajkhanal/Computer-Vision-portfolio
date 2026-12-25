import math

def binary_cross_entropy(y, p):
    epsilon = 1e-7
    p = max(epsilon, min(1 - epsilon, p))

    return -(y * math.log(p) + (1 - y) * math.log(1 - p))

actual = 1

predictions = [0.99, 0.90, 0.60, 0.10, 0.01]

for prediction in predictions:
    loss = binary_cross_entropy(actual, prediction)

    print(
        f"Prediction: {prediction:.2f} "
        f"Loss: {loss:.3f}"
    )