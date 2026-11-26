import numpy as np
def inverse_2x2(mat: list[list[float]]) -> list[list[float]] | None:
    """
    Calculate the inverse of a 2x2 matrix.
    
    Args:
        matrix: A 2x2 matrix represented as [[a, b], [c, d]]
    
    Returns:
        The inverse matrix as a 2x2 list, or None if the matrix is singular
        (i.e., determinant equals zero)
    """
    # Your code here
    a,b,c,d = mat[0][0], mat[0][1], mat[1][0], mat[1][1]
    det = (a*d - b*c)
    a,b,c,d = d,-b,-c,a
    return None if det==0 else (1/det)*(np.array([[a,b],[c,d]]))