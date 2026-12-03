"""Backward-compatible evaluation entry point.

The canonical training/evaluation implementation lives in `models.train` and
uses the shared 16-feature schema. This wrapper avoids the legacy script's
implicit inclusion of the optional `url` column as a model feature.
"""

from models.train import train_model


if __name__ == "__main__":
    train_model()
