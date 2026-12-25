import numpy as np

# 30 frames, 21 landmarks, 3 coordinates
sequence = np.zeros((30, 21, 3))

print("Shape:", sequence.shape)

# Combine the landmarks and coordinates
flattened = sequence.reshape(30, 63)

print("New shape:", flattened.shape)