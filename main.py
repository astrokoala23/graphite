from models.linreg import *
import numpy as np

# Dummy training data
X = np.array([[1.0, 3.0], [2.5, 7.5], [2.1, -0.5]])
y_true = np.array([[1.0], [2.0], [0.5]])

lin = LinearRegressionNormal()
lin.fit(X, y_true)


print(f"Final Predictions: \n{lin.predict(X)}")