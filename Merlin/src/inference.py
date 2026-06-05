import os
import pandas as pd
import joblib
from src.config import MODEL_PATH, PIPELINE_PATH, PROCESSED_DATA_DIR
from src.features import FeaturePipeline

def run_batch_inference(subscribers_df, visits_df, netflix_df, optimal_threshold=0.3):
    """
    Loads trained pipeline and model, extracts features, predicts churn probability,
    and returns a ranked dataframe of subscribers by risk.
    """
    print("Initializing batch inference...")
    
    # 1. Load pipeline and model
    if not os.path.exists(MODEL_PATH) or not os.path.exists(PIPELINE_PATH):
        raise FileNotFoundError("Model or Pipeline files do not exist. Please train the model first.")
        
    pipeline = FeaturePipeline.load(PIPELINE_PATH)
    model = joblib.load(MODEL_PATH)
    
    # 2. Extract features
    print("Extracting features for batch inference...")
    # Generate feature matrix
    X_features = pipeline.transform(subscribers_df, visits_df, netflix_df)
    
    # 3. Predict probabilities
    print("Scoring subscribers...")
    churn_probs = model.predict_proba(X_features)[:, 1]
    
    # 4. Compile results
    results_df = subscribers_df.copy()
    
    # Map probability back using subscriber_id
    prob_map = pd.Series(churn_probs, index=X_features.index)
    results_df["churn_probability"] = results_df["subscriber_id"].map(prob_map)
    
    # Assign risk categories based on threshold
    def get_risk_tier(p):
        if pd.isna(p):
            return "Unknown"
        if p >= optimal_threshold:
            return "High"
        elif p >= 0.15:
            return "Medium"
        else:
            return "Low"
            
    results_df["risk_category"] = results_df["churn_probability"].apply(get_risk_tier)
    
    # Sort by probability descending (highest risk first)
    results_df = results_df.sort_values(by="churn_probability", ascending=False)
    
    # Save predictions
    output_path = os.path.join(PROCESSED_DATA_DIR, "batch_predictions.csv")
    results_df.to_csv(output_path, index=False)
    print(f"Batch prediction results saved to {output_path}")
    print(f"Scored {len(results_df)} subscribers. High Risk Count: {(results_df['risk_category'] == 'High').sum()}")
    
    return results_df
