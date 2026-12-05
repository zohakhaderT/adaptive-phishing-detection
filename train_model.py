"""Backward-compatible entry point for canonical model training.

Prefer `python -m models.train`.
"""

from models.train import train_model


if __name__ == "__main__":
    train_model()
