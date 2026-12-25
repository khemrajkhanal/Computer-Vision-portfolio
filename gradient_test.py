import math

# Input features
dx = 0.12
dy = 0.01

# Correct label
actual = 1

# Initial parameters
weight_x = 8.0
weight_y = -2.0
bias = -0.5

# Training setting
learning_rate = 0.1


def sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))

    exp_x = math.exp(x)
    return exp_x / (1 + exp_x)


for step in range(10):

    # 1. Forward calculation
    score = dx * weight_x + dy * weight_y + bias

    prediction = sigmoid(score)

    # 2. Binary cross-entropy loss
    # Calculated directly from the score for numerical stability
    loss = (
        max(score, 0)
        - actual * score
        + math.log1p(math.exp(-abs(score)))
    )

    # 3. Backpropagation
    score_gradient = prediction - actual

    gradient_x = score_gradient * dx
    gradient_y = score_gradient * dy
    gradient_bias = score_gradient

    # 4. Show current results
    print(
        f"Step {step:02d} | "
        f"Prediction {prediction:.4f} | "
        f"Loss {loss:.4f} | "
        f"Weight X {weight_x:.4f} | "
        f"Bias {bias:.4f}"
    )

    # 5. Gradient descent
    weight_x -= learning_rate * gradient_x
    weight_y -= learning_rate * gradient_y
    bias -= learning_rate * gradient_bias