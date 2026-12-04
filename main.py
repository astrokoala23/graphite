from models.linreg import *
import numpy as np

# Dummy training data
X_train = np.array([1, 2, 3])
y_train = np.array([1, 4, 9])

lin = LinearRegressionGD()
lin.fit(X_train, y_train)

X_test = np.array([10.0])

print(f"Final Predictions: \n{lin.predict(X_test)}")