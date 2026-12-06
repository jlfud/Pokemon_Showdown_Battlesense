"""Test random forest training for action type prediction."""

from pathlib import Path
import json
import joblib
import pytest
from src.models.train_rf import train_rf


def test_train_rf_produces_model_files(tmp_path):
    """RandomForest training creates model, preprocessor, and metadata."""
    data_dir = Path("data/processed")
    model_dir = tmp_path / "models"

    result = train_rf(data_dir, model_dir)

    assert (model_dir / "v1_rf_model.joblib").exists()
    assert (model_dir / "v1_rf_metadata.json").exists()
    assert result["validation_examples"] > 0
    assert 0.0 <= result["rf"]["accuracy"] <= 1.0
    assert 0.0 <= result["rf"]["balanced_accuracy"] <= 1.0


def test_rf_model_is_loadable(tmp_path):
    """Saved RandomForest model can be loaded and used for prediction."""
    data_dir = Path("data/processed")
    model_dir = tmp_path / "models"

    train_rf(data_dir, model_dir)

    model = joblib.load(model_dir / "v1_rf_model.joblib")
    assert model is not None
    assert hasattr(model, 'predict')
