
from collections import deque


class ReplayBuffer:
    """Store verified labeled samples for model adaptation."""

    def __init__(self, capacity=1000):
        if capacity <= 0:
            raise ValueError("capacity must be greater than zero")

        self.capacity = capacity
        self.samples = deque(maxlen=capacity)

    def add_samples(self, samples):
        """Add only samples with verified labels."""
        added = 0

        for sample in samples:
            if sample.get("label_verified") is not True:
                continue

            if sample.get("label") not in (0, 1):
                continue

            if not isinstance(sample.get("url"), str):
                continue

            self.samples.append(sample.copy())
            added += 1

        return added

    def get_samples(self, batch_size=100):
        """Return the most recent samples as a list."""
        if batch_size <= 0:
            return []

        return list(self.samples)[-batch_size:]

    def __len__(self):
        return len(self.samples)
