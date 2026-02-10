from collections import deque
import numpy as np

class TemporalMonitor:
    def __init__(self, window_size=50):
        self.window_size = window_size
        self.buffer = deque(maxlen=window_size)

    def update(self, value):
        if value is not None:
            self.buffer.append(value)

    def mean(self):
        if not self.buffer:
            return None
        return np.mean(self.buffer)

    def std(self):
        if not self.buffer:
            return None
        return np.std(self.buffer)

    def latest(self):
        if not self.buffer:
            return None
        return self.buffer[-1]