import math

# Each example contains (dx, dy, label)
training_data = [
    (0.12, 0.01, 1),
    (0.08, 0.02, 1),
    (0.15, -0.01, 1),
    (-0.10, 0.01, 0),
    (-0.08, 0.03, 0),
    (0.01, 0.15, 0)
]

weight_x = 0.0
weight_y = 0.0
bias = 0.0

learning_rate = 1
epochs = 2000


def sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))

    exp_x = math.exp(x)
    return exp_x / (1 + exp_x)


for epoch in range(epochs):

    total_loss = 0.0

    gradient_x = 0.0
    gradient_y = 0.0
    gradient_bias = 0.0

    # Process every training example
    for dx, dy, actual in training_data:

        # Forward pass
        score = dx * weight_x + dy * weight_y + bias
        prediction = sigmoid(score)

        # Binary cross-entropy from the score
        loss = (
            max(score, 0)
            - actual * score
            + math.log1p(math.exp(-abs(score)))
        )

        total_loss += loss

        # Calculate gradients
        error = prediction - actual

        gradient_x += error * dx
        gradient_y += error * dy
        gradient_bias += error

    # Average across the dataset
    count = len(training_data)

    total_loss /= count

    gradient_x /= count
    gradient_y /= count
    gradient_bias /= count

    # Update parameters
    weight_x -= learning_rate * gradient_x
    weight_y -= learning_rate * gradient_y
    bias -= learning_rate * gradient_bias

    # Display progress
    if epoch % 200 == 0 or epoch == epochs - 1:
        print(
            f"Epoch {epoch:04d} | "
            f"Loss {total_loss:.4f} | "
            f"Wx {weight_x:.4f} | "
            f"Wy {weight_y:.4f} | "
            f"Bias {bias:.4f}"
        )


# Try new examples after training
print("\nNew predictions")

test_data = [
    (0.11, 0.01),
    (-0.09, 0.02),
    (0.10, -0.02),
    (0.00, 0.12)
]

for dx, dy in test_data:

    score = dx * weight_x + dy * weight_y + bias

    probability = sigmoid(score)

    predicted = 1 if probability >= 0.5 else 0

    print(
        f"dx={dx:.2f}, dy={dy:.2f} | "
        f"Probability={probability:.3f} | "
        f"Class={predicted}"
    )