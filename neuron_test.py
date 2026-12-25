import math

dx = -0.12
dy = 0.01

weight_x = 8.0
weight_y = -2.0
bias = -0.5

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

score = dx * weight_x + dy * weight_y + bias
output = sigmoid(score)

print("Score:", round(score, 3))
print("Output:", round(output, 3))