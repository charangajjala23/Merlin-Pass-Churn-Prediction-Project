import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.features import FeaturePipeline

@pytest.fixture
def dummy_data():
    anchor_date = datetime(2025, 11, 30)
    
    # Subscriber profiles
    subscribers = pd.DataFrame([
        {
            "subscriber_id": "SUB_001",
            "signup_date": (anchor_date - timedelta(days=100)).strftime("%Y-%m-%d"),
            "age": 25,
            "gender": "Female",
            "region": "North",
            "tier": "Standard",
            "monthly_fee": 14.99,
            "churn_label": 0
        },
        {
            "subscriber_id": "SUB_002",  # User with 0 theater visits
            "signup_date": (anchor_date - timedelta(days=50)).strftime("%Y-%m-%d"),
            "age": 45,
            "gender": "Male",
            "region": "South",
            "tier": "Premium",
            "monthly_fee": 24.99,
            "churn_label": 1
        }
    ])
    
    # Theater visits
    # SUB_001 has 3 visits: 90 days ago, 20 days ago, 5 days ago
    visits = pd.DataFrame([
        {
            "visit_id": "V01",
            "subscriber_id": "SUB_001",
            "visit_date": (anchor_date - timedelta(days=90)).strftime("%Y-%m-%d"),
            "genre": "Action",
            "ticket_price_saved": 12.0
        },
        {
            "visit_id": "V02",
            "subscriber_id": "SUB_001",
            "visit_date": (anchor_date - timedelta(days=20)).strftime("%Y-%m-%d"),
            "genre": "Comedy",
            "ticket_price_saved": 15.0
        },
        {
            "visit_id": "V03",
            "subscriber_id": "SUB_001",
            "visit_date": (anchor_date - timedelta(days=5)).strftime("%Y-%m-%d"),
            "genre": "Action",
            "ticket_price_saved": 10.0
        }
    ])
    
    # Netflix engagement logs (2 months each)
    netflix = pd.DataFrame([
        {
            "subscriber_id": "SUB_001",
            "month": "2025-10",
            "netflix_hours_per_week": 10.0,
            "netflix_subscribed": 1
        },
        {
            "subscriber_id": "SUB_001",
            "month": "2025-11",
            "netflix_hours_per_week": 12.0,
            "netflix_subscribed": 1
        },
        {
            "subscriber_id": "SUB_002",
            "month": "2025-10",
            "netflix_hours_per_week": 25.0,
            "netflix_subscribed": 1
        },
        {
            "subscriber_id": "SUB_002",
            "month": "2025-11",
            "netflix_hours_per_week": 30.0,
            "netflix_subscribed": 1
        }
    ])
    
    return subscribers, visits, netflix

def test_feature_extraction_dimensions(dummy_data):
    subscribers, visits, netflix = dummy_data
    pipeline = FeaturePipeline(anchor_date="2025-11-30")
    
    raw_feats = pipeline.extract_raw_features(subscribers, visits, netflix)
    
    # Should have same rows as subscribers
    assert len(raw_feats) == 2
    assert "total_visits" in raw_feats.columns
    assert "visit_velocity" in raw_feats.columns

def test_feature_extraction_zero_visits(dummy_data):
    subscribers, visits, netflix = dummy_data
    pipeline = FeaturePipeline(anchor_date="2025-11-30")
    
    raw_feats = pipeline.extract_raw_features(subscribers, visits, netflix)
    
    # Check user with zero visits (SUB_002)
    sub2_row = raw_feats[raw_feats["subscriber_id"] == "SUB_002"].iloc[0]
    assert sub2_row["total_visits"] == 0
    assert sub2_row["total_savings"] == 0.0
    assert sub2_row["days_since_last_visit"] == 50  # should default to tenure_days

def test_feature_extraction_values(dummy_data):
    subscribers, visits, netflix = dummy_data
    pipeline = FeaturePipeline(anchor_date="2025-11-30")
    
    raw_feats = pipeline.extract_raw_features(subscribers, visits, netflix)
    
    # Check user with 3 visits (SUB_001)
    sub1_row = raw_feats[raw_feats["subscriber_id"] == "SUB_001"].iloc[0]
    assert sub1_row["total_visits"] == 3
    assert sub1_row["total_savings"] == 37.0
    assert sub1_row["visits_last_30d"] == 2  # visits at 20 days and 5 days ago
    assert sub1_row["visits_last_90d"] == 3
    assert sub1_row["days_since_last_visit"] == 5  # most recent is 5 days ago
    
    # Check mean Netflix hours
    assert sub1_row["mean_netflix_hours"] == 11.0  # (10 + 12)/2
    sub2_row = raw_feats[raw_feats["subscriber_id"] == "SUB_002"].iloc[0]
    assert sub2_row["mean_netflix_hours"] == 27.5  # (25 + 30)/2
    
def test_pipeline_transform(dummy_data):
    subscribers, visits, netflix = dummy_data
    pipeline = FeaturePipeline(anchor_date="2025-11-30")
    
    X_trans = pipeline.fit_transform(subscribers, visits, netflix)
    
    # Check transformed shape and index
    assert X_trans.shape[0] == 2
    assert "SUB_001" in X_trans.index
    assert "SUB_002" in X_trans.index
    
    # Preprocessor shouldn't leave any NaNs
    assert not X_trans.isna().any().any()
