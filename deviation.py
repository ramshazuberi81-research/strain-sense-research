import numpy as np

def cosine_distance(a, b):
    """
    Calculate cosine distance between two vectors.
    
    Args:
        a, b: numpy arrays (unit vectors)
    
    Returns:
        float between 0 (same direction) and 2 (opposite direction), or None if inputs are None
    """
    if a is None or b is None:
        return None
    return 1 - np.dot(a, b)