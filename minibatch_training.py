import math
import random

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

learning_rate = 1.0
batch_size = 2
epochs = 2000

random.seed(42)


def sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))

    exp_x = math.exp(x)
    return exp_x / (1 + exp_x)


for epoch in range(epochs):

    random.shuffle(training_data)

    epoch_loss = 0.0

    # Select one mini-batch at a time
    for start in range(0, len(training_data), batch_size):

        batch = training_data[start:start + batch_size]

        gradient_x = 0.0
        gradient_y = 0.0
        gradient_bias = 0.0

        for dx, dy, actual in batch:

            score = dx * weight_x + dy * weight_y + bias

            prediction = sigmoid(score)

            loss = (
                max(score, 0)
                - actual * score
                + math.log1p(math.exp(-abs(score)))
            )

            epoch_loss += loss

            error = prediction - actual

            gradient_x += error * dx
            gradient_y += error * dy
            gradient_bias += error

        # Average gradients within this batch
        count = len(batch)

        gradient_x /= count
        gradient_y /= count
        gradient_bias /= count

        # Update weights after each batch
        weight_x -= learning_rate * gradient_x
        weight_y -= learning_rate * gradient_y
        bias -= learning_rate * gradient_bias

    average_loss = epoch_loss / len(training_data)

    if epoch % 200 == 0 or epoch == epochs - 1:
        print(
            f"Epoch {epoch:04d} | "
            f"Loss {average_loss:.4f} | "
            f"Wx {weight_x:.4f} | "
            f"Wy {weight_y:.4f} | "
            f"Bias {bias:.4f}"
        )