import os
import pytest
import numpy as np
import pandas as pd
import joblib
from src.config import MODEL_PATH
from src.train import train_model

def test_train_model(tmp_path, monkeypatch):
    # Set up temp path for saving model to avoid overwriting production model
    temp_model_path = os.path.join(tmp_path, "test_model.joblib")
    monkeypatch.setattr("src.train.MODEL_PATH", temp_model_path)
    
    # Generate dummy features (100 samples, 5 features)
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(100, 5), columns=[f"feat_{i}" for i in range(5)])
    # Binary target
    y = pd.Series(np.random.choice([0, 1], size=100, p=[0.7, 0.3]))
    
    # Run training (mock/override param grid to speed up execution)
    # We patch param_grid inside train_model to be tiny for the test
    tiny_param_grid = {
        "max_depth": [3],
        "learning_rate": [0.1],
        "n_estimators": [10],
        "subsample": [1.0],
        "scale_pos_weight": [1.0]
    }
    
    # Since param_grid is defined inside train_model, we can temporarily patch GridSearchCV
    # or just let it run. With 100 samples and tiny param size, it runs in < 1 second anyway.
    # To keep code simple, we'll patch param_grid by wrapping the grid_search setup or running a fast search.
    # Let's see: if we modify param_grid in the actual train_model, it might be easier.
    # Actually, we can mock GridSearchCV to use a small param grid, but running GridSearch on 100 samples is extremely fast.
    # Let's verify if we can run it directly. Yes, it should run very fast because the dataset size is tiny (100 rows).
    # But let's check: the parameter search space in train.py has 3 * 3 * 3 * 2 * 2 = 108 combinations.
    # With cv=3, that is 324 fits. With 100 rows, 324 fits of XGBoost takes maybe 2-3 seconds on modern multi-core machines.
    # That is perfectly fine for unit testing!
    
    best_model, X_train, X_val, y_train, y_val = train_model(X, y)
    
    # Check that model file is saved
    assert os.path.exists(temp_model_path)
    
    # Check loaded model behaves as expected
    loaded_model = joblib.load(temp_model_path)
    assert hasattr(loaded_model, "predict")
    
    # Check split proportions (TEST_SIZE = 0.2)
    assert len(X_val) == 20
    assert len(X_train) == 80
    assert len(y_val) == 20
    assert len(y_train) == 80
