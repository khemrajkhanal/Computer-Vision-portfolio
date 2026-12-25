import numpy as np

rng = np.random.default_rng(42)

# Training examples
x_train = np.linspace(-1, 1, 12)

y_train = (
    np.sin(2.5 * x_train)
    + rng.normal(0, 0.18, size=12)
)

# Separate validation examples
x_val = np.linspace(-1, 1, 100)

y_val = (
    np.sin(2.5 * x_val)
    + rng.normal(0, 0.18, size=100)
)

for degree in [1, 5, 11]:

    model = np.polynomial.Polynomial.fit(
        x_train, y_train, degree
    )

    train_predictions = model(x_train)
    val_predictions = model(x_val)

    train_loss = np.mean(
        (train_predictions - y_train) ** 2
    )

    val_loss = np.mean(
        (val_predictions - y_val) ** 2
    )

    print(
        f"Degree {degree:2d} | "
        f"Train loss {train_loss:.4f} | "
        f"Validation loss {val_loss:.4f}"
    )