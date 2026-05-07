def add(U: list[float], V: list[float]): 
    """Returns the addition vector for U and V."""

    assert len(U) == len(V), "Vectors must have same length."
    return [U[i] + V[i] for i in range(len(U))]

def sub(U: list[float], V: list[float]):
    """Returns the substraction vector for U and V."""

    assert len(U) == len(V), "Vectors must have same length."
    return [U[i] - V[i] for i in range(len(U))]

def scalar_multiplication(scalar: float, V: list[float]): 
    """ Returns the vector V scaled by some scalar."""
    return [scalar * v for v in V]

def multiply(V: list[float], M: list[list[float]]): 
    """Multiplies the vector V with a matrix M."""

    assert len(V) == len(M), "Number of rows must be equal to number of columns."  
    x = [sum([V[i] * M[i][j] for i in range(len(V))]) for j in range(len(M[0]))]
    return x

def transpose(M):  
    """Transposes the matrix M."""
    return [list(row) for row in zip(*M)]

def mean_square_error(U: list[float], V: list[float]) -> float:
    """Calculates the mean square error for two vectors U and V."""

    assert len(U) == len(V), "Vectors must have same length."
    x = [(U[i] - V[i]) ** 2 for i in range(len(U))]
    return sum(x) / len(U)

def argmax(V: list[float]) -> int:
    """Returns the index into the list V with maximal value."""
    if len(V) == 0:
        return None
    else:
        max = V[0]
        for i in range(len(V)):
            if max <= V[i]:
                max = V[i]

        idx_max = V.index(max)
    return idx_max

def categorical(label: int, classes:int=10) -> list[int]:
    """
    Returns a categorical zero-vector of length 10, 
    with a 1 in the label'th entry in the list.
    """
    assert label <= classes, "Label-nr. is greater than length of class vector."
    vector = [0] * classes
    vector[label] = 1
    return vector