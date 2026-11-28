import numpy as np
def linear_regression_normal_equation(X: list[list[float]], y: list[float]) -> list[float]:
    X,y = np.array(X),np.array(y)
    theta = np.matmul(np.linalg.inv(np.matmul(X.T,X)),np.matmul(X.T,y))
    return theta