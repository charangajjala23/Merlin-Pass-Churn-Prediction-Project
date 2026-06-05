import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import joblib
from src.config import RANDOM_STATE, PIPELINE_PATH

class FeaturePipeline:
    """
    Orchestrates the extraction of behavioral, temporal, and competitive features
    from raw logs, and applies standard preprocessing (imputation, scaling, encoding).
    """
    def __init__(self, anchor_date="2025-11-30"):
        self.anchor_date = pd.to_datetime(anchor_date)
        self.preprocessor = None
        self.feature_names = None
        self.numeric_features = [
            "age", "monthly_fee", "tenure_days", "total_visits", "total_savings",
            "savings_per_visit", "visits_last_30d", "visits_last_90d", "visits_last_180d",
            "visit_velocity", "days_since_last_visit", "mean_netflix_hours", "max_netflix_hours",
            "netflix_to_theater_ratio", "pct_action", "pct_scifi", "pct_comedy", "pct_drama",
            "pct_horror", "pct_adventure"
        ]
        self.categorical_features = ["gender", "region", "tier"]
        self.passthrough_features = ["is_netflix_subscribed"]

    def extract_raw_features(self, subscribers_df, visits_df, netflix_df):
        """
        Aggregates raw tables into a single raw feature matrix.
        """
        # Ensure dates are datetime objects
        subscribers = subscribers_df.copy()
        subscribers["signup_date"] = pd.to_datetime(subscribers["signup_date"])
        
        visits = visits_df.copy()
        visits["visit_date"] = pd.to_datetime(visits["visit_date"])
        
        netflix = netflix_df.copy()
        
        # 1. Demographic & Tenure Features
        subscribers["tenure_days"] = (self.anchor_date - subscribers["signup_date"]).dt.days
        # Clip tenure to positive values in case of signup date errors
        subscribers["tenure_days"] = subscribers["tenure_days"].clip(lower=1)
        
        # 2. Theater Visit aggregations
        # Filter visits up to anchor date
        visits = visits[visits["visit_date"] <= self.anchor_date]
        
        # Aggregate visits per subscriber
        visit_counts = visits.groupby("subscriber_id").size().rename("total_visits")
        visit_savings = visits.groupby("subscriber_id")["ticket_price_saved"].sum().rename("total_savings")
        
        # Recency (days since last visit)
        last_visit_date = visits.groupby("subscriber_id")["visit_date"].max()
        days_since_last = (self.anchor_date - last_visit_date).dt.days.rename("days_since_last_visit")
        
        # Windowed frequencies
        visits_30 = visits[visits["visit_date"] >= (self.anchor_date - pd.Timedelta(days=30))]
        visits_30_count = visits_30.groupby("subscriber_id").size().rename("visits_last_30d")
        
        visits_90 = visits[visits["visit_date"] >= (self.anchor_date - pd.Timedelta(days=90))]
        visits_90_count = visits_90.groupby("subscriber_id").size().rename("visits_last_90d")
        
        visits_180 = visits[visits["visit_date"] >= (self.anchor_date - pd.Timedelta(days=180))]
        visits_180_count = visits_180.groupby("subscriber_id").size().rename("visits_last_180d")
        
        # Genre preferences
        genre_pivot = pd.crosstab(visits["subscriber_id"], visits["genre"])
        genre_pct = genre_pivot.div(genre_pivot.sum(axis=1), axis=0)
        # Rename columns to match expected list
        genre_pct = genre_pct.rename(columns={
            "Action": "pct_action",
            "Sci-Fi": "pct_scifi",
            "Comedy": "pct_comedy",
            "Drama": "pct_drama",
            "Horror": "pct_horror",
            "Adventure": "pct_adventure"
        })
        # Ensure all columns exist
        for col in ["pct_action", "pct_scifi", "pct_comedy", "pct_drama", "pct_horror", "pct_adventure"]:
            if col not in genre_pct.columns:
                genre_pct[col] = 0.0
        genre_pct = genre_pct[["pct_action", "pct_scifi", "pct_comedy", "pct_drama", "pct_horror", "pct_adventure"]]
        
        # Combine visit features
        visit_features = pd.concat([
            visit_counts, visit_savings, days_since_last,
            visits_30_count, visits_90_count, visits_180_count, genre_pct
        ], axis=1).fillna(0)
        
        # 3. Netflix Survey Aggregations
        netflix_mean = netflix.groupby("subscriber_id")["netflix_hours_per_week"].mean().rename("mean_netflix_hours")
        netflix_max = netflix.groupby("subscriber_id")["netflix_hours_per_week"].max().rename("max_netflix_hours")
        
        # Get subscription status of the most recent survey month
        netflix_sorted = netflix.sort_values(by=["subscriber_id", "month"])
        netflix_sub = netflix_sorted.groupby("subscriber_id")["netflix_subscribed"].last().rename("is_netflix_subscribed")
        
        netflix_features = pd.concat([netflix_mean, netflix_max, netflix_sub], axis=1).fillna(0)
        
        # Merge everything into subscribers
        df = subscribers.merge(visit_features, on="subscriber_id", how="left")
        df = df.merge(netflix_features, on="subscriber_id", how="left")
        
        # Fill missing visit fields (for subscribers with 0 visits)
        visit_cols_to_zero = [
            "total_visits", "total_savings", "visits_last_30d", "visits_last_90d", "visits_last_180d",
            "pct_action", "pct_scifi", "pct_comedy", "pct_drama", "pct_horror", "pct_adventure"
        ]
        df[visit_cols_to_zero] = df[visit_cols_to_zero].fillna(0)
        
        # If they have 0 visits, their days_since_last_visit defaults to their tenure
        df["days_since_last_visit"] = df["days_since_last_visit"].fillna(df["tenure_days"])
        
        # Fill missing Netflix fields to 0
        df[["mean_netflix_hours", "max_netflix_hours", "is_netflix_subscribed"]] = df[
            ["mean_netflix_hours", "max_netflix_hours", "is_netflix_subscribed"]
        ].fillna(0)
        
        # Derive Ratio & Velocity features
        # Savings per visit
        df["savings_per_visit"] = np.where(df["total_visits"] > 0, df["total_savings"] / df["total_visits"], 0.0)
        
        # Velocity: ratio of visits in last 30d to monthly avg of last 90d
        # We add 0.1 to denominator to avoid division by zero
        df["visit_velocity"] = df["visits_last_30d"] / (df["visits_last_90d"] / 3.0 + 0.1)
        
        # Netflix to Theater ratio: mean netflix weekly hours / weekly theater visits
        weekly_theater_visits = df["total_visits"] / (df["tenure_days"] / 7.0)
        df["netflix_to_theater_ratio"] = df["mean_netflix_hours"] / (weekly_theater_visits + 0.1)
        
        return df

    def fit(self, subscribers_df, visits_df, netflix_df):
        """
        Fits the preprocessing pipeline.
        """
        df = self.extract_raw_features(subscribers_df, visits_df, netflix_df)
        
        # Set up scikit-learn preprocessing pipeline
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])
        
        passthrough_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0))
        ])
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, self.numeric_features),
                ("cat", categorical_transformer, self.categorical_features),
                ("pass", passthrough_transformer, self.passthrough_features)
            ]
        )
        
        # Fit the preprocessor
        self.preprocessor.fit(df)
        
        # Retrieve feature names after one-hot encoding
        ohe_categories = self.preprocessor.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(self.categorical_features)
        self.feature_names = self.numeric_features + list(ohe_categories) + self.passthrough_features
        return self

    def transform(self, subscribers_df, visits_df, netflix_df):
        """
        Transforms the raw tables into preprocessed features using the fitted preprocessor.
        """
        if self.preprocessor is None:
            raise ValueError("FeaturePipeline is not fitted yet. Call fit() first.")
            
        df = self.extract_raw_features(subscribers_df, visits_df, netflix_df)
        X_trans = self.preprocessor.transform(df)
        
        # Convert back to DataFrame for easier inspection/usage
        return pd.DataFrame(X_trans, columns=self.feature_names, index=df["subscriber_id"])

    def fit_transform(self, subscribers_df, visits_df, netflix_df):
        return self.fit(subscribers_df, visits_df, netflix_df).transform(subscribers_df, visits_df, netflix_df)
        
    def save(self, path=PIPELINE_PATH):
        """Saves the pipeline to disk."""
        joblib.dump(self, path)
        print(f"Saved feature pipeline to {path}")

    @staticmethod
    def load(path=PIPELINE_PATH):
        """Loads a saved pipeline from disk."""
        print(f"Loading feature pipeline from {path}")
        return joblib.load(path)
