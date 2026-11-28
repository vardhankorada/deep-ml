import numpy as np

def linear_regression_gradient_descent(X: np.ndarray, y: np.ndarray, alpha: float, iterations: int) -> np.ndarray:
    m, n = X.shape
    y = y.reshape(-1, 1)  # Ensure y is a column vector
    theta = np.zeros((n, 1))  # Initialize weights to zeros

    for it in range(iterations):
        grad = calc_grad(theta,X,y)
        theta = theta - alpha * grad

    return theta.flatten()

def calc_grad(theta,X,y):
    y_pred = np.matmul(X,theta)
    grad = 1/X.shape[0] * np.matmul(X.T,np.subtract(y_pred,y))
    return grad