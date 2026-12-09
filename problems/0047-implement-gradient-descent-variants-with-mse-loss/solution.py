import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    # Your code here
    for epoch_num in range(n_epochs):
        if method=='batch':
            weights = np.subtract(weights,learning_rate*calc_grad(X,y,weights))
        elif method=='stochastic':
            for i in range(y.shape[0]):
                weights = np.subtract(weights,learning_rate*calc_grad(X[i:i+1],y[i:i+1],weights))
        else:
            for i in range(0,y.shape[0],batch_size):
                weights = np.subtract(weights,learning_rate*calc_grad(X[i:i+batch_size],y[i:i+batch_size],weights))
    return weights

def calc_grad(X_b,y_b,weights):
    return 2/(y_b.shape[0]) * np.matmul(X_b.T,(np.subtract(np.matmul(X_b,weights),y_b)))
