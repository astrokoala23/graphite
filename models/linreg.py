import numpy as np

class LinearRegressionNormal:
    def __init__(self):
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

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


class LinearRegressionGD:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.epochs):
            # predicting
            y_pred = np.dot(X, self.weights) + self.bias
            
            # MSE loss 
            loss = np.mean((y - y_pred) ** 2)
            self.loss_history.append(loss)

            # gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)

            # move backwards and adjust
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

        return self

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias