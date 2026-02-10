import numpy as np

class Baseline:
    def __init__(self):
        self.baseline_embedding = None

    def compute(self, embeddings):
        """
        Compute the average embedding normalized to unit length.
        
        Args:
            embeddings: list of numpy arrays
            
        Returns:
            Normalized mean embedding or None if empty
        """
        if not embeddings:
            return None
        avg = np.mean(embeddings, axis=0)
        self.baseline_embedding = avg / np.linalg.norm(avg)
        return self.baseline_embedding

    def get(self):
        """Return the computed baseline embedding."""
        return self.baseline_embedding