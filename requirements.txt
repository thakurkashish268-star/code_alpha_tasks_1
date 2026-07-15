"""
=============================================================
  TASK 1: CREDIT SCORING MODEL
  Author: [Your Name]
  Dataset: Synthetic realistic credit data (1000 applicants)
  Goal: Predict if a person will DEFAULT on a loan (Yes/No)
  Models: Logistic Regression, Decision Tree, Random Forest
=============================================================
"""

# ── Imports ────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings, os
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, roc_curve
)

# ── 1. Generate Dataset ─────────────────────────────────────────
def generate_credit_data(n=1000, random_state=42):
    """
    Generate realistic synthetic credit data.
    Each row = one loan applicant with financial features.
    Target: 0 = Good (will repay), 1 = Default (won't repay)
    """
    np.random.seed(random_state)

    age                = np.random.randint(21, 65, n)
    monthly_income     = np.random.randint(15000, 150000, n)
    loan_amount        = np.random.randint(50000, 1000000, n)
    existing_debts     = np.random.randint(0, 500000, n)
    months_employed    = np.random.randint(1, 240, n)
    missed_payments    = np.random.randint(0, 10, n)
    num_credit_cards   = np.random.randint(0, 8, n)
    credit_utilization = np.round(np.random.uniform(0, 1, n), 2)
    employment_type    = np.random.choice(["Salaried","Self-Employed","Unemployed"], n, p=[0.6,0.3,0.1])
    education          = np.random.choice(["High School","Graduate","Post-Graduate"], n, p=[0.3,0.5,0.2])
    loan_purpose       = np.random.choice(["Home","Car","Education","Personal","Business"], n)

    # Default score: realistic combination of risk factors
    default_score = (
        0.35 * (missed_payments / 10) +
        0.25 * np.clip(existing_debts / (monthly_income * 12 + 1), 0, 1) +
        0.20 * credit_utilization +
        0.10 * (1 - months_employed / 240) +
        0.10 * np.clip(loan_amount / (monthly_income * 12 + 1), 0, 1)
    )
    default_score += np.random.normal(0, 0.08, n)
    default = (default_score > 0.45).astype(int)

    df = pd.DataFrame({
        "age": age, "monthly_income": monthly_income,
        "loan_amount": loan_amount, "existing_debts": existing_debts,
        "months_employed": months_employed, "missed_payments": missed_payments,
        "num_credit_cards": num_credit_cards, "credit_utilization": credit_utilization,
        "employment_type": employment_type, "education": education,
        "loan_purpose": loan_purpose, "default": default
    })
    return df

# ── 2. Preprocess ───────────────────────────────────────────────
def preprocess(df):
    """Encode categoricals, split, and scale features."""
    X = df.drop(columns=["default"])
    y = df["default"]
    X = pd.get_dummies(X, columns=["employment_type","education","loan_purpose"], drop_first=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    return X_train_s, X_test_s, y_train, y_test, X.columns, scaler

# ── 3. Train Models ─────────────────────────────────────────────
def train_models(X_train, y_train):
    """Train Logistic Regression, Decision Tree, and Random Forest."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    }
    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train, y_train)
    return models

# ── 4. Evaluate ─────────────────────────────────────────────────
def evaluate(models, X_test, y_test):
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC for each model."""
    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "Accuracy":  accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall":    recall_score(y_test, y_pred, zero_division=0),
            "F1-Score":  f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC":   roc_auc_score(y_test, y_prob),
        }
    return results

# ── 5. Visualise ────────────────────────────────────────────────
def visualise(models, results, X_test, y_test, feature_names, output_dir="."):
    """Generate 4-panel evaluation dashboard and save as PNG."""
    os.makedirs(output_dir, exist_ok=True)
    palette = ["#4C72B0","#DD8452","#55A868"]
    sns.set_style("whitegrid")

    fig = plt.figure(figsize=(20, 16))
    fig.suptitle("Credit Scoring Model — Evaluation Dashboard", fontsize=18, fontweight="bold")
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.35)

    # Panel 1: Model comparison
    ax1 = fig.add_subplot(gs[0, 0])
    metrics_df = pd.DataFrame(results).T
    metrics_df[["Accuracy","F1-Score","ROC-AUC"]].plot(kind="bar", ax=ax1, color=palette, edgecolor="black", width=0.65)
    ax1.set_title("Model Comparison", fontweight="bold")
    ax1.set_ylim(0, 1.15); ax1.set_ylabel("Score")
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=15, ha="right")
    for container in ax1.containers:
        ax1.bar_label(container, fmt="%.2f", fontsize=8, padding=2)

    # Panel 2: Confusion matrix
    ax2 = fig.add_subplot(gs[0, 1])
    rf  = models["Random Forest"]
    cm  = confusion_matrix(y_test, rf.predict(X_test))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Good","Default"], yticklabels=["Good","Default"],
                ax=ax2, linewidths=1, annot_kws={"size":13})
    ax2.set_title("Confusion Matrix (Random Forest)", fontweight="bold")
    ax2.set_xlabel("Predicted"); ax2.set_ylabel("Actual")

    # Panel 3: ROC curves
    ax3 = fig.add_subplot(gs[1, 0])
    for (name, model), color in zip(models.items(), palette):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax3.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})", color=color, lw=2)
    ax3.plot([0,1],[0,1],"k--", lw=1.2, label="Random Guess")
    ax3.set_title("ROC Curves", fontweight="bold")
    ax3.set_xlabel("False Positive Rate"); ax3.set_ylabel("True Positive Rate")
    ax3.legend(fontsize=9)

    # Panel 4: Feature importances
    ax4 = fig.add_subplot(gs[1, 1])
    fi  = pd.DataFrame({"Feature": feature_names, "Importance": rf.feature_importances_})
    fi  = fi.sort_values("Importance", ascending=True).tail(12)
    ax4.barh(fi["Feature"], fi["Importance"], color="#4C72B0", edgecolor="black")
    ax4.set_title("Top 12 Feature Importances (Random Forest)", fontweight="bold")
    ax4.set_xlabel("Importance Score")

    out_path = os.path.join(output_dir, "credit_scoring_dashboard.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Dashboard saved → {out_path}")
    plt.close()

# ── Main ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  CREDIT SCORING MODEL")
    print("=" * 55)

    print("\n[1/4] Generating dataset...")
    df = generate_credit_data()
    print(f"  Shape: {df.shape} | Default rate: {df['default'].mean():.1%}")

    print("\n[2/4] Preprocessing...")
    X_train, X_test, y_train, y_test, feat_names, scaler = preprocess(df)

    print("\n[3/4] Training models...")
    models = train_models(X_train, y_train)

    print("\n[4/4] Evaluating...")
    results = evaluate(models, X_test, y_test)

    print("\n── Results ──────────────────────────────────────")
    print(pd.DataFrame(results).T.round(3).to_string())

    print("\n── Best Model Report (Random Forest) ───────────")
    rf_pred = models["Random Forest"].predict(X_test)
    print(classification_report(y_test, rf_pred, target_names=["Good","Default"], zero_division=0))

    print("\nGenerating dashboard...")
    visualise(models, results, X_test, y_test, feat_names, output_dir="outputs")
    print("\n✅ Done!")
