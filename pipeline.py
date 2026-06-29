"""
Hospital Patient 30-Day Readmission Risk — End-to-End ML Pipeline
==================================================================
Domain  : Healthcare
Task    : Binary classification (readmitted within 30 days: Yes / No)
Models  : Logistic Regression, Random Forest, Gradient Boosting
Metrics : ROC-AUC, F1, Precision, Recall, Brier Score
"""

import os, warnings, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, roc_curve, f1_score, precision_score,
    recall_score, confusion_matrix, classification_report,
    brier_score_loss, average_precision_score, precision_recall_curve
)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
os.makedirs("reports/figures", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

# ── Palette ───────────────────────────────────────────────────────────────────
CLR = dict(
    primary="#1A6B9A", danger="#C0392B", success="#1E8A5E",
    warn="#D4891A", neutral="#6C757D", light="#EAF3FB"
)
sns.set_theme(style="whitegrid", font_scale=1.05)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. SYNTHETIC DATASET  (mimics UCI Diabetes / MIMIC-style structure)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_patient_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age        = rng.integers(18, 90, n)
    gender     = rng.choice(["Male","Female"], n, p=[0.48, 0.52])
    n_diagnoses = rng.integers(1, 10, n)
    n_procedures = rng.integers(0, 8, n)
    n_medications = rng.integers(1, 25, n)
    los        = rng.integers(1, 20, n)          # length of stay (days)
    n_er_visits = rng.choice([0,1,2,3,4], n, p=[0.45,0.28,0.15,0.08,0.04])
    n_prev_admissions = rng.choice([0,1,2,3,4,5], n,
                                    p=[0.40,0.25,0.17,0.10,0.05,0.03])
    hba1c      = rng.choice(["Normal","Abnormal","Not measured"], n,
                              p=[0.28,0.42,0.30])
    insulin    = rng.choice(["No","Steady","Up","Down"], n,
                              p=[0.46,0.26,0.16,0.12])
    discharge  = rng.choice(["Home","SNF","Home Health","AMA","Transfer"], n,
                              p=[0.55,0.18,0.17,0.04,0.06])
    primary_dx = rng.choice(
        ["Diabetes","Circulatory","Respiratory","Injury","Digestive","Other"], n,
        p=[0.22,0.25,0.16,0.10,0.12,0.15]
    )
    comorbidity_score = (
        (age > 65).astype(int)
        + (n_diagnoses > 5).astype(int)
        + (n_prev_admissions > 1).astype(int)
        + (hba1c == "Abnormal").astype(int) * rng.integers(0, 2, n)
        + rng.integers(0, 3, n)
    )

    # Readmission probability (logistic with true coefficients)
    log_odds = (
        -3.2
        + 0.025 * age
        + 0.18  * n_prev_admissions
        + 0.12  * n_er_visits
        + 0.08  * n_diagnoses
        + 0.06  * los
        - 0.04  * n_medications
        + 0.40  * (hba1c == "Abnormal").astype(int)
        + 0.55  * (discharge == "AMA").astype(int)
        + 0.30  * (discharge == "Transfer").astype(int)
        - 0.25  * (discharge == "Home Health").astype(int)
        + 0.20  * (primary_dx == "Circulatory").astype(int)
        + rng.normal(0, 0.5, n)
    )
    prob = 1 / (1 + np.exp(-log_odds))
    readmitted = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame(dict(
        age=age, gender=gender,
        n_diagnoses=n_diagnoses, n_procedures=n_procedures,
        n_medications=n_medications, length_of_stay=los,
        n_er_visits=n_er_visits, n_prev_admissions=n_prev_admissions,
        hba1c_result=hba1c, insulin=insulin,
        discharge_disposition=discharge, primary_diagnosis=primary_dx,
        comorbidity_score=comorbidity_score,
        readmitted_30d=readmitted
    ))
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 2. PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess(df: pd.DataFrame):
    df = df.copy()
    cat_cols = ["gender","hba1c_result","insulin","discharge_disposition","primary_diagnosis"]
    for c in cat_cols:
        df[c] = LabelEncoder().fit_transform(df[c])

    X = df.drop("readmitted_30d", axis=1)
    y = df["readmitted_30d"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    joblib.dump(scaler, "models/scaler.pkl")
    return X_tr, X_te, y_tr, y_te, X_tr_s, X_te_s, X.columns.tolist()


# ═══════════════════════════════════════════════════════════════════════════════
# 3. MODEL TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def train_models(X_tr_s, y_tr):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=0.5, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=300, max_depth=8,
                                                      min_samples_leaf=20, random_state=42, n_jobs=-1),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=200, max_depth=4,
                                                           learning_rate=0.05, random_state=42),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, m in models.items():
        cv_scores = cross_val_score(m, X_tr_s, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1)
        m.fit(X_tr_s, y_tr)
        results[name] = dict(model=m, cv_auc=cv_scores.mean(), cv_std=cv_scores.std())
        joblib.dump(m, f"models/{name.replace(' ','_')}.pkl")
        print(f"  {name:<25} CV AUC = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 4. EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(results, X_te_s, y_te, feature_names, X_tr_s, y_tr):
    metrics = {}
    for name, r in results.items():
        m   = r["model"]
        prob = m.predict_proba(X_te_s)[:, 1]
        pred = (prob >= 0.40).astype(int)          # clinical threshold
        metrics[name] = dict(
            auc      = roc_auc_score(y_te, prob),
            f1       = f1_score(y_te, pred),
            precision= precision_score(y_te, pred),
            recall   = recall_score(y_te, pred),
            brier    = brier_score_loss(y_te, prob),
            avg_prec = average_precision_score(y_te, prob),
            prob     = prob,
            pred     = pred,
        )
    return metrics


# ═══════════════════════════════════════════════════════════════════════════════
# 5. VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════════════════

COLORS3 = [CLR["primary"], CLR["success"], CLR["warn"]]

def plot_eda(df: pd.DataFrame):
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle("Patient Data — EDA Overview", fontsize=15, fontweight="bold", y=1.01)
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # 1. Class balance
    ax = fig.add_subplot(gs[0, 0])
    vc  = df["readmitted_30d"].value_counts()
    bars = ax.bar(["Not Readmitted","Readmitted 30d"], vc.values,
                  color=[CLR["success"], CLR["danger"]], edgecolor="white", width=0.5)
    for b, v in zip(bars, vc.values):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+40,
                f"{v:,}\n({v/len(df)*100:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_title("Class Distribution"); ax.set_ylabel("Patients")

    # 2. Age by outcome
    ax = fig.add_subplot(gs[0, 1])
    for label, grp, c in [(0,"No readmission",CLR["success"]),(1,"Readmitted",CLR["danger"])]:
        sns.kdeplot(df[df["readmitted_30d"]==label]["age"], ax=ax, label=grp,
                    color=c, fill=True, alpha=0.30, linewidth=2)
    ax.set_title("Age Distribution by Outcome"); ax.set_xlabel("Age"); ax.legend(fontsize=8)

    # 3. Readmission rate by discharge
    ax = fig.add_subplot(gs[0, 2])
    rate = df.groupby("discharge_disposition")["readmitted_30d"].mean().sort_values(ascending=False)
    ax.barh(rate.index, rate.values*100, color=CLR["primary"], edgecolor="white")
    ax.set_title("Readmission Rate by\nDischarge Disposition")
    ax.set_xlabel("Readmission Rate (%)")

    # 4. Prior admissions vs readmission
    ax = fig.add_subplot(gs[1, 0])
    rate2 = df.groupby("n_prev_admissions")["readmitted_30d"].mean() * 100
    ax.plot(rate2.index, rate2.values, marker="o", color=CLR["primary"], linewidth=2, markersize=7)
    ax.fill_between(rate2.index, rate2.values, alpha=0.15, color=CLR["primary"])
    ax.set_title("Readmission Rate vs.\nPrior Admissions"); ax.set_xlabel("# Prior Admissions")
    ax.set_ylabel("Readmission Rate (%)")

    # 5. HbA1c vs readmission
    ax = fig.add_subplot(gs[1, 1])
    rate3 = df.groupby("hba1c_result")["readmitted_30d"].mean().sort_values(ascending=False) * 100
    ax.bar(rate3.index, rate3.values, color=[CLR["danger"],CLR["warn"],CLR["success"]],
           edgecolor="white", width=0.5)
    ax.set_title("Readmission Rate by HbA1c"); ax.set_ylabel("Readmission Rate (%)")

    # 6. Length of stay distribution
    ax = fig.add_subplot(gs[1, 2])
    for label, grp, c in [(0,"No readmission",CLR["success"]),(1,"Readmitted",CLR["danger"])]:
        sns.histplot(df[df["readmitted_30d"]==label]["length_of_stay"],
                     ax=ax, color=c, alpha=0.50, bins=18, label=grp)
    ax.set_title("Length of Stay by Outcome"); ax.set_xlabel("Days"); ax.legend(fontsize=8)

    plt.savefig("reports/figures/01_eda.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 01_eda.png")


def plot_correlation(df: pd.DataFrame):
    num = df.select_dtypes(include=np.number)
    corr = num.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, square=True, linewidths=0.4,
                cbar_kws={"shrink":0.8}, ax=ax, annot_kws={"size":8})
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig("reports/figures/02_correlation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 02_correlation.png")


def plot_model_comparison(results_dict, metrics):
    names  = list(metrics.keys())
    aucs   = [metrics[n]["auc"]   for n in names]
    f1s    = [metrics[n]["f1"]    for n in names]
    recalls= [metrics[n]["recall"]for n in names]
    briers = [metrics[n]["brier"] for n in names]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle("Model Comparison — Test Set Performance", fontsize=13, fontweight="bold")

    for ax, vals, title, ylim in zip(
        axes,
        [aucs, f1s, recalls, briers],
        ["ROC-AUC","F1 Score","Recall","Brier Score (↓ better)"],
        [(0.5,1.0),(0.0,1.0),(0.0,1.0),(0.0,0.3)]
    ):
        bars = ax.bar(names, vals, color=COLORS3, edgecolor="white", width=0.5)
        ax.set_ylim(*ylim); ax.set_title(title)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig("reports/figures/03_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 03_model_comparison.png")


def plot_roc_pr(metrics, y_te):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("ROC & Precision-Recall Curves", fontsize=13, fontweight="bold")

    for (name, m), color in zip(metrics.items(), COLORS3):
        fpr, tpr, _ = roc_curve(y_te, m["prob"])
        ax1.plot(fpr, tpr, lw=2, color=color, label=f"{name} (AUC={m['auc']:.3f})")
        prec, rec, _ = precision_recall_curve(y_te, m["prob"])
        ax2.plot(rec, prec, lw=2, color=color, label=f"{name} (AP={m['avg_prec']:.3f})")

    ax1.plot([0,1],[0,1],"--", color="gray", lw=1)
    ax1.set_xlabel("False Positive Rate"); ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve"); ax1.legend(fontsize=8)

    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve"); ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("reports/figures/04_roc_pr.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 04_roc_pr.png")


def plot_confusion_matrices(metrics, y_te):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Confusion Matrices (threshold = 0.40)", fontsize=13, fontweight="bold")

    for ax, (name, m) in zip(axes, metrics.items()):
        cm = confusion_matrix(y_te, m["pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No Readmit","Readmit"],
                    yticklabels=["No Readmit","Readmit"],
                    linewidths=0.5, cbar=False, annot_kws={"size":13})
        ax.set_title(name, fontsize=11); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig("reports/figures/05_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 05_confusion_matrices.png")


def plot_feature_importance(results_dict, feature_names, X_te_s, y_te):
    """Permutation importance for best model (Gradient Boosting)."""
    model = results_dict["Gradient Boosting"]["model"]
    r = permutation_importance(model, X_te_s, y_te, n_repeats=15, random_state=42, n_jobs=-1)
    idx  = np.argsort(r.importances_mean)[::-1][:12]
    names_sorted = [feature_names[i] for i in idx]
    means = r.importances_mean[idx]
    stds  = r.importances_std[idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names_sorted[::-1], means[::-1], xerr=stds[::-1],
                   color=CLR["primary"], edgecolor="white", capsize=4, alpha=0.85)
    ax.set_title("Feature Importance — Gradient Boosting\n(Permutation, Test Set)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Decrease in ROC-AUC")
    plt.tight_layout()
    plt.savefig("reports/figures/06_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 06_feature_importance.png")


def plot_calibration(metrics, y_te):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0,1],[0,1],"--", color="gray", lw=1.2, label="Perfect calibration")
    for (name, m), color in zip(metrics.items(), COLORS3):
        frac_pos, mean_pred = calibration_curve(y_te, m["prob"], n_bins=10)
        ax.plot(mean_pred, frac_pos, marker="o", lw=2, color=color, label=name)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction Positives (Actual)")
    ax.set_title("Calibration Curves", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig("reports/figures/07_calibration.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 07_calibration.png")


def plot_risk_stratification(metrics, y_te):
    """Bin predicted probabilities into risk tiers and show actual rate."""
    prob = metrics["Gradient Boosting"]["prob"]
    df_risk = pd.DataFrame({"prob": prob, "actual": y_te.values})
    df_risk["tier"] = pd.cut(df_risk["prob"],
        bins=[0,0.15,0.25,0.35,0.50,1.0],
        labels=["Very Low\n<15%","Low\n15-25%","Medium\n25-35%","High\n35-50%","Very High\n>50%"])

    summary = df_risk.groupby("tier", observed=True).agg(
        actual_rate=("actual","mean"),
        n=("actual","count")
    ).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Risk Stratification — Gradient Boosting", fontsize=13, fontweight="bold")

    colors = [CLR["success"], "#6BAE75", CLR["warn"], "#D4601A", CLR["danger"]]
    bars = ax1.bar(summary["tier"], summary["actual_rate"]*100, color=colors, edgecolor="white")
    for b, (_, row) in zip(bars, summary.iterrows()):
        ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
                 f"{row['actual_rate']*100:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax1.set_title("Actual Readmission Rate per Risk Tier")
    ax1.set_ylabel("Actual Readmission Rate (%)")

    ax2.bar(summary["tier"], summary["n"], color=colors, edgecolor="white")
    ax2.set_title("Number of Patients per Risk Tier")
    ax2.set_ylabel("Count")

    plt.tight_layout()
    plt.savefig("reports/figures/08_risk_stratification.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 08_risk_stratification.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "═"*60)
    print("  PATIENT 30-DAY READMISSION RISK — ML PIPELINE")
    print("═"*60)

    print("\n[1/6] Generating patient dataset …")
    df = generate_patient_data(n=5000)
    df.to_csv("data/patient_records.csv", index=False)
    print(f"      {len(df):,} patients | readmission rate: {df['readmitted_30d'].mean()*100:.1f}%")

    print("\n[2/6] EDA visualisations …")
    plot_eda(df)
    plot_correlation(df)

    print("\n[3/6] Preprocessing & feature engineering …")
    X_tr, X_te, y_tr, y_te, X_tr_s, X_te_s, feat_names = preprocess(df)
    print(f"      Train: {len(X_tr):,}  |  Test: {len(X_te):,}")

    print("\n[4/6] Training models (5-fold CV) …")
    results_dict = train_models(X_tr_s, y_tr)

    print("\n[5/6] Evaluating on test set …")
    metrics = evaluate(results_dict, X_te_s, y_te, feat_names, X_tr_s, y_tr)
    for name, m in metrics.items():
        print(f"  {name:<25}  AUC={m['auc']:.4f}  F1={m['f1']:.4f}  "
              f"Recall={m['recall']:.4f}  Brier={m['brier']:.4f}")

    print("\n[6/6] Generating charts …")
    plot_model_comparison(results_dict, metrics)
    plot_roc_pr(metrics, y_te)
    plot_confusion_matrices(metrics, y_te)
    plot_feature_importance(results_dict, feat_names, X_te_s, y_te)
    plot_calibration(metrics, y_te)
    plot_risk_stratification(metrics, y_te)

    # Best model report
    best = max(metrics, key=lambda n: metrics[n]["auc"])
    bm   = metrics[best]
    print(f"\n{'─'*60}")
    print(f"  Best model: {best}")
    print(f"  ROC-AUC  : {bm['auc']:.4f}")
    print(f"  F1 Score : {bm['f1']:.4f}")
    print(f"  Recall   : {bm['recall']:.4f}  (fraction of at-risk patients caught)")
    print(f"  Precision: {bm['precision']:.4f}")
    print(f"  Brier    : {bm['brier']:.4f}")
    print(f"  Outputs  → reports/figures/   models/")
    print(f"{'─'*60}\n")

    return df, metrics, feat_names

if __name__ == "__main__":
    main()
