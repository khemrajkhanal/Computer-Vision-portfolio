train_signers = [1, 2, 3, 4, 5, 6]
validation_signers = [7, 8]
test_signers = [9, 10]

print("Training:", train_signers)
print("Validation:", validation_signers)
print("Testing:", test_signers)

print(
    "Training and test overlap:",
    set(train_signers) & set(test_signers)
)