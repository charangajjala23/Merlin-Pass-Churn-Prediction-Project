import os
import pandas as pd
from src.config import (
    SUBSCRIBERS_PATH, THEATER_VISITS_PATH, NETFLIX_ENGAGEMENT_PATH, 
    FEATURE_MATRIX_PATH
)
from src.data_generator import generate_synthetic_data
from src.features import FeaturePipeline
from src.train import train_model
from src.evaluate import evaluate_model
from src.inference import run_batch_inference

def main():
    print("="*60)
    print("MERLIN PASS CHURN PREDICTION PIPELINE (LOCAL FLOW)")
    print("="*60)
    
    # Step 1: Generate Synthetic Data if not exists
    if not (os.path.exists(SUBSCRIBERS_PATH) and 
            os.path.exists(THEATER_VISITS_PATH) and 
            os.path.exists(NETFLIX_ENGAGEMENT_PATH)):
        print("\n--- STEP 1: Generating Raw Datasets ---")
        generate_synthetic_data(num_subscribers=6000)
    else:
        print("\n--- STEP 1: Raw datasets already exist. Skipping generation. ---")
        
    # Read raw datasets
    subscribers_df = pd.read_csv(SUBSCRIBERS_PATH)
    visits_df = pd.read_csv(THEATER_VISITS_PATH)
    netflix_df = pd.read_csv(NETFLIX_ENGAGEMENT_PATH)
    
    # Step 2: Feature Engineering & Preprocessing
    print("\n--- STEP 2: Extracting Features & Fitting Pipeline ---")
    pipeline = FeaturePipeline()
    
    # Extract raw features (we store it locally for visibility/debugging)
    raw_features_df = pipeline.extract_raw_features(subscribers_df, visits_df, netflix_df)
    raw_features_df.to_csv(FEATURE_MATRIX_PATH, index=False)
    print(f"Aggregated raw feature matrix saved to {FEATURE_MATRIX_PATH}")
    
    # Transform features (standardization, imputation, one-hot encoding)
    X = pipeline.fit_transform(subscribers_df, visits_df, netflix_df)
    
    # The target is the churn label
    y = raw_features_df.set_index("subscriber_id")["churn_label"]
    
    # Align indices just in case
    X = X.loc[y.index]
    
    # Save the pipeline
    pipeline.save()
    
    # Step 3: Model Training
    print("\n--- STEP 3: Training & Tuning XGBoost Classifier ---")
    best_model, X_train, X_val, y_train, y_val = train_model(X, y)
    
    # Step 4: Model Evaluation & Business Utility
    print("\n--- STEP 4: Evaluating Model & Calculating Financial Impact ---")
    eval_results = evaluate_model(best_model, X_val, y_val, pipeline.feature_names)
    optimal_thresh = eval_results["optimal_threshold"]
    
    # Step 5: Run Batch Inference
    print("\n--- STEP 5: Executing Batch Inference for Active Subscribers ---")
    # For inference, let's pretend we are scoring all active subscribers to prioritize retention outreach
    # Active subscribers are those who haven't churned yet in the dataset
    active_subs = subscribers_df[subscribers_df["churn_label"] == 0]
    
    run_batch_inference(
        subscribers_df=active_subs,
        visits_df=visits_df,
        netflix_df=netflix_df,
        optimal_threshold=optimal_thresh
    )
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)

if __name__ == "__main__":
    main()
