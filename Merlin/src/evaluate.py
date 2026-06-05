import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, 
    auc, precision_recall_curve, average_precision_score
)
from src.config import REPORTS_DIR

def evaluate_model(model, X_val, y_val, feature_names):
    """
    Computes model metrics, saves evaluation charts, and runs business utility analysis.
    """
    print("Evaluating model...")
    y_probs = model.predict_proba(X_val)[:, 1]
    y_pred = model.predict(X_val)
    
    # 1. Print Standard Classification Metrics
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(y_val, y_pred))
    print("="*50)
    
    # Save text report
    with open(os.path.join(REPORTS_DIR, "classification_report.txt"), "w") as f:
        f.write(classification_report(y_val, y_pred))
    
    # 2. Confusion Matrix
    cm = confusion_matrix(y_val, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Retained", "Churned"], yticklabels=["Retained", "Churned"])
    plt.title("Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()
    
    # 3. ROC & Precision-Recall Curves
    fpr, tpr, _ = roc_curve(y_val, y_probs)
    roc_auc = auc(fpr, tpr)
    
    precision, recall, _ = precision_recall_curve(y_val, y_probs)
    ap = average_precision_score(y_val, y_probs)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # ROC Curve
    ax1.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC Curve (AUC = {roc_auc:.3f})")
    ax1.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("Receiver Operating Characteristic (ROC)")
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)
    
    # PR Curve
    ax2.plot(recall, precision, color="blue", lw=2, label=f"PR Curve (AP = {ap:.3f})")
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve")
    ax2.legend(loc="lower left")
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "roc_pr_curves.png"), dpi=150)
    plt.close()
    
    # 4. Feature Importance
    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(x=feat_imp.values[:15], y=feat_imp.index[:15], palette="viridis")
    plt.title("Top 15 Feature Importances (XGBoost)")
    plt.xlabel("Importance Score")
    plt.ylabel("Features")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "feature_importances.png"), dpi=150)
    plt.close()
    
    # 5. Business Utility & Lift Curve Analysis
    # Let's calculate the financial impact of running a targeted marketing campaign.
    # Assumed Parameters:
    monthly_revenue = 25.00  # Cost of subscription per month
    promo_cost = 5.00        # Cost to send promo (e.g., voucher/discount)
    success_rate = 0.40      # Percentage of targeted churners who accept and stay
    
    # Baseline Cost (Do Nothing):
    # Every actual churner is a loss of monthly_revenue.
    total_subscribers = len(y_val)
    actual_churners = y_val.sum()
    baseline_loss = actual_churners * monthly_revenue
    
    # Loop over different decision thresholds to find optimal threshold
    thresholds = np.linspace(0.01, 0.99, 100)
    savings_list = []
    
    for thresh in thresholds:
        # Determine who we target based on the threshold
        predicted_churn = (y_probs >= thresh).astype(int)
        
        # Calculate outcomes
        tp = ((predicted_churn == 1) & (y_val == 1)).sum()
        fp = ((predicted_churn == 1) & (y_val == 0)).sum()
        fn = ((predicted_churn == 0) & (y_val == 1)).sum()
        
        # Financial Impact:
        # 1. Promos sent to TP: cost is TP * promo_cost.
        #    Expected revenue saved is TP * success_rate * monthly_revenue.
        #    Net outcome for TPs = (TP * success_rate * monthly_revenue) - (TP * promo_cost)
        # 2. Promos sent to FP (wasted): cost is FP * promo_cost.
        # 3. FNs (not targeted, but churned): loss is FN * monthly_revenue.
        
        cost_of_campaign = (tp + fp) * promo_cost
        revenue_saved = tp * success_rate * monthly_revenue
        revenue_lost = fn * monthly_revenue
        
        total_loss_with_campaign = cost_of_campaign - revenue_saved + revenue_lost
        
        # Savings = Baseline Loss - Total Loss With Campaign
        # (Since doing nothing loses 'baseline_loss', savings is positive if we lose less)
        savings = baseline_loss - total_loss_with_campaign
        savings_list.append(savings)
        
    optimal_idx = np.argmax(savings_list)
    optimal_thresh = thresholds[optimal_idx]
    max_savings = savings_list[optimal_idx]
    
    print(f"\nBusiness Utility Analysis:")
    print(f"  - Baseline loss if we do nothing: ${baseline_loss:,.2f}")
    print(f"  - Max campaign savings: ${max_savings:,.2f} at classification threshold {optimal_thresh:.2f}")
    
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, savings_list, color="green", lw=2.5, label="Net Cost Savings ($)")
    plt.axvline(optimal_thresh, color="red", linestyle="--", label=f"Optimal Threshold ({optimal_thresh:.2f})")
    plt.title("Business Value / Cost Savings Curve")
    plt.xlabel("Churn Prediction Decision Threshold")
    plt.ylabel("Estimated Net Savings ($)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "business_savings_curve.png"), dpi=150)
    plt.close()
    
    # Save a summary markdown metrics file
    with open(os.path.join(REPORTS_DIR, "metrics_summary.md"), "w") as f:
        f.write(f"""# Model Evaluation & Business Value Summary

## Core Metrics
- **Validation ROC-AUC**: {roc_auc:.4f}
- **Validation Average Precision**: {ap:.4f}

## Business Impact Summary (Validation Set Size: {total_subscribers})
- **Total Churners**: {actual_churners}
- **Baseline Cost of Churn (Do Nothing)**: ${baseline_loss:,.2f}
- **Max Net Savings with Target Promo**: **${max_savings:,.2f}**
- **Optimal Targeting Threshold**: {optimal_thresh:.2f}

*(Assuming: Monthly Sub Fee = ${monthly_revenue:.2f}, Promo Cost = ${promo_cost:.2f}, Promo Success Rate = {success_rate*100:.1f}%)*
""")
        
    print(f"All evaluation reports and charts saved to {REPORTS_DIR}")
    return {
        "roc_auc": roc_auc,
        "avg_precision": ap,
        "optimal_threshold": optimal_thresh,
        "max_savings": max_savings,
        "baseline_loss": baseline_loss
    }
