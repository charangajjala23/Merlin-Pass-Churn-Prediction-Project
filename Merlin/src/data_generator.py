import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from src.config import SUBSCRIBERS_PATH, THEATER_VISITS_PATH, NETFLIX_ENGAGEMENT_PATH, RANDOM_STATE

def generate_synthetic_data(num_subscribers=5000, start_year=2025):
    """
    Generates synthetic datasets with a realistic customer churn signal.
    
    The scenario:
    - Subscribers have a Merlin Pass.
    - Observation window: Jan 1, 2025 to Nov 30, 2025.
    - Target label: Did the customer churn in December 2025?
    - Signal: Drop in recent theater visits velocity + high Netflix weekly hours = High Churn Risk.
    """
    print(f"Generating synthetic data for {num_subscribers} subscribers...")
    np.random.seed(RANDOM_STATE)
    
    # ----------------------------------------------------
    # 1. Generate Subscribers
    # ----------------------------------------------------
    sub_ids = [f"SUB_{i:04d}" for i in range(1, num_subscribers + 1)]
    
    # Signup dates: spread out from late 2024 to mid-2025
    base_date = datetime(start_year - 1, 6, 1)
    signup_dates = [base_date + timedelta(days=int(np.random.randint(0, 365))) for _ in range(num_subscribers)]
    
    ages = np.random.randint(18, 70, size=num_subscribers)
    genders = np.random.choice(["Female", "Male", "Non-binary"], size=num_subscribers, p=[0.49, 0.48, 0.03])
    regions = np.random.choice(["North", "South", "East", "West"], size=num_subscribers, p=[0.35, 0.25, 0.20, 0.20])
    tiers = np.random.choice(["Standard", "Premium", "VIP"], size=num_subscribers, p=[0.60, 0.30, 0.10])
    
    tier_fee_map = {"Standard": 14.99, "Premium": 24.99, "VIP": 39.99}
    monthly_fees = [tier_fee_map[t] for t in tiers]
    
    # Define latent risk factors to determine churn probability in December 2025
    # Standard churn rate ~ 10%. We build the probability model:
    # Churn Prob = Base Prob + Age Factor + Netflix Factor + Footfall Velocity Factor
    netflix_hours_latent = np.random.exponential(scale=12.0, size=num_subscribers)  # average ~12 hrs/week
    # Bound netflix hours between 0 and 50
    netflix_hours_latent = np.clip(netflix_hours_latent, 0, 50)
    
    # Footfall change velocity (latent): 1.0 means steady, < 1.0 means decline, > 1.0 means increase
    # High Netflix watch time correlates with a decline in theater visits
    velocity_latent = 1.0 - (netflix_hours_latent / 60.0) + np.random.normal(0, 0.15, size=num_subscribers)
    velocity_latent = np.clip(velocity_latent, 0.05, 2.0)
    
    # Churn probability calculation
    churn_prob = 0.05  # Base probability (5%)
    
    # Netflix effect: high hours increases churn risk
    churn_prob += 0.25 * (netflix_hours_latent > 18)
    
    # Footfall decline effect: low velocity increases churn risk
    churn_prob += 0.40 * (velocity_latent < 0.6)
    
    # Demographics effect: younger subscribers churn slightly more
    churn_prob += 0.10 * (ages < 30)
    
    # Noise and bounds
    churn_prob = np.clip(churn_prob + np.random.normal(0, 0.05, size=num_subscribers), 0.0, 0.95)
    
    # Determine churn status for December 2025
    churn_december = (np.random.rand(num_subscribers) < churn_prob).astype(int)
    
    subscribers_df = pd.DataFrame({
        "subscriber_id": sub_ids,
        "signup_date": [d.strftime("%Y-%m-%d") for d in signup_dates],
        "age": ages,
        "gender": genders,
        "region": regions,
        "tier": tiers,
        "monthly_fee": monthly_fees,
        "churn_label": churn_december
    })
    
    # ----------------------------------------------------
    # 2. Generate Theater Visits (Jan 1, 2025 to Nov 30, 2025)
    # ----------------------------------------------------
    print("Generating theater visit logs...")
    visit_records = []
    observation_end = datetime(start_year, 11, 30)
    
    genres = ["Action", "Sci-Fi", "Comedy", "Drama", "Horror", "Adventure"]
    genre_probs = [0.25, 0.20, 0.20, 0.15, 0.10, 0.10]
    
    for idx, row in subscribers_df.iterrows():
        sub_id = row["subscriber_id"]
        signup_dt = datetime.strptime(row["signup_date"], "%Y-%m-%d")
        
        # Determine visit frequency based on tier and latent velocity
        base_visits_per_month = {"Standard": 1.5, "Premium": 2.5, "VIP": 4.0}[row["tier"]]
        
        # Calculate monthly visits for each active month from signup to observation end
        current_dt = max(signup_dt, datetime(start_year, 1, 1))
        
        # Total active days in observation window
        active_days = (observation_end - current_dt).days
        if active_days <= 0:
            continue
            
        months_active = active_days / 30.0
        
        # Generate visits month-by-month to apply the latent velocity (decline over time)
        temp_dt = current_dt
        while temp_dt <= observation_end:
            # Determine velocity weight for this month
            # Churners see a decline towards the end of the year
            months_since_start = (temp_dt - datetime(start_year, 1, 1)).days / 30.0
            
            # Interpolate velocity: start at normal (1.0), evolve towards latent velocity
            current_velocity = 1.0 + (velocity_latent[idx] - 1.0) * min(1.0, months_since_start / 10.0)
            
            expected_visits = max(0, base_visits_per_month * current_velocity)
            num_visits_this_month = np.random.poisson(expected_visits)
            
            for _ in range(num_visits_this_month):
                # Distribute visits randomly within the current month
                visit_day = np.random.randint(1, 29)
                visit_date = datetime(temp_dt.year, temp_dt.month, visit_day)
                
                # Double check dates are in observation window and after signup
                if signup_dt <= visit_date <= observation_end:
                    saved = np.round(np.random.uniform(9.50, 16.50), 2)
                    visit_records.append({
                        "visit_id": f"VIS_{len(visit_records) + 1:06d}",
                        "subscriber_id": sub_id,
                        "visit_date": visit_date.strftime("%Y-%m-%d"),
                        "genre": np.random.choice(genres, p=genre_probs),
                        "ticket_price_saved": saved
                    })
            # Advance one month
            # Simplistic month increment
            if temp_dt.month == 12:
                break
            else:
                temp_dt = datetime(temp_dt.year, temp_dt.month + 1, 1)
                
    visits_df = pd.DataFrame(visit_records)
    
    # ----------------------------------------------------
    # 3. Generate Netflix Engagement Survey Logs (Monthly)
    # ----------------------------------------------------
    print("Generating Netflix engagement data...")
    netflix_records = []
    
    for idx, row in subscribers_df.iterrows():
        sub_id = row["subscriber_id"]
        signup_dt = datetime.strptime(row["signup_date"], "%Y-%m-%d")
        
        start_month_dt = max(signup_dt, datetime(start_year, 1, 1))
        temp_dt = start_month_dt
        
        while temp_dt <= observation_end:
            # Weekly hours fluctuates slightly around their latent value
            weekly_hours = max(0.0, netflix_hours_latent[idx] + np.random.normal(0, 1.5))
            weekly_hours = np.round(weekly_hours, 1)
            
            has_subscription = int(weekly_hours > 2.0)  # subscribed if they watch more than 2 hrs/week
            
            netflix_records.append({
                "subscriber_id": sub_id,
                "month": temp_dt.strftime("%Y-%m"),
                "netflix_hours_per_week": weekly_hours,
                "netflix_subscribed": has_subscription
            })
            
            if temp_dt.month == 12:
                break
            else:
                temp_dt = datetime(temp_dt.year, temp_dt.month + 1, 1)
                
    netflix_df = pd.DataFrame(netflix_records)
    
    # Save datasets
    subscribers_df.to_csv(SUBSCRIBERS_PATH, index=False)
    visits_df.to_csv(THEATER_VISITS_PATH, index=False)
    netflix_df.to_csv(NETFLIX_ENGAGEMENT_PATH, index=False)
    
    print("Data generation complete!")
    print(f"Subscribers: {len(subscribers_df)}")
    print(f"Theater Visits: {len(visits_df)}")
    print(f"Netflix survey responses: {len(netflix_df)}")
    print(f"Overall Churn Rate: {subscribers_df['churn_label'].mean() * 100:.2f}%")

if __name__ == "__main__":
    generate_synthetic_data()
