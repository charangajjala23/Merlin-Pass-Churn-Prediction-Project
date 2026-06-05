import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
import joblib
from src.config import MODEL_PATH, RANDOM_STATE, TEST_SIZE

def train_model(X, y):
    """
    Splits the data, tunes hyperparameters of XGBoost using Grid Search,
    trains the best model on all training data, and serializes the model.
    """
    print("Splitting data into train and validation sets...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"Train set shape: {X_train.shape}, Churn rate: {y_train.mean()*100:.2f}%")
    print(f"Validation set shape: {X_val.shape}, Churn rate: {y_val.mean()*100:.2f}%")
    
    print("Setting up XGBoost hyperparameter search...")
    # Standard parameters to search
    param_grid = {
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
        "n_estimators": [50, 100, 200],
        "subsample": [0.8, 1.0],
        "scale_pos_weight": [1.0, (1 - y_train.mean()) / y_train.mean()] # account for class imbalance
    }
    
    xgb = XGBClassifier(
        random_state=RANDOM_STATE,
        use_label_encoder=False,
        eval_metric="logloss"
    )
    
    # 3-Fold Cross-Validation to prevent overfitting
    grid_search = GridSearchCV(
        estimator=xgb,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=3,
        verbose=1,
        n_jobs=-1
    )
    
    print("Fitting Grid Search...")
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best ROC-AUC score: {grid_search.best_score_:.4f}")
    
    best_model = grid_search.best_estimator_
    
    # Evaluate on validation set
    val_auc = best_model.score(X_val, y_val)
    print(f"Validation Accuracy: {val_auc:.4f}")
    
    # Save the model
    joblib.dump(best_model, MODEL_PATH)
    print(f"Model successfully saved to {MODEL_PATH}")
    
    return best_model, X_train, X_val, y_train, y_val
