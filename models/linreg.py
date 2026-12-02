import numpy as np

class LinearRegressionNormal:
    def __init__(self):
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        # Column of 1s so biases can be matrix multiplied easily
        X_b = np.c_[np.ones((X.shape[0], 1)), X]

        # The scariest math equation I've ever seen
        theta = np.linalg.pinv(
            X_b.T @ X_b
        ) @ X_b.T @ y

        # Bias takes the first column, weights are all the rest
        self.bias = theta[0]
        self.weights = theta[1:]

        return self

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias
