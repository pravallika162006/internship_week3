"""
Week 3: Compare Simple Predictors
Run: python compare_predictors.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.model_selection import (
    KFold, StratifiedKFold, cross_val_score, train_test_split
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42

def main():
    report = []
    report.append("WEEK 3 — SUPERVISED PREDICTION COMPARISON")
    report.append("=" * 48)

    # CLASSIFICATION: built-in Wine dataset; three wine classes.
    wine = load_wine()
    Xc, yc = wine.data, wine.target
    Xc_dev, Xc_test, yc_dev, yc_test = train_test_split(
        Xc, yc, test_size=0.20, random_state=RANDOM_STATE, stratify=yc
    )
    classifiers = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)
        ),
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0))
    }
    cv_class = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    class_scores = {}
    report += [
        "",
        "1. CLASSIFICATION — BUILT-IN WINE DATASET",
        f"Features: {Xc.shape[1]} numeric chemical measurements",
        f"Target: wine class category (3 classes: {list(wine.target_names)})",
        f"Development rows: {len(Xc_dev)}; held-out test rows: {len(Xc_test)}",
        "Validation: 5-fold stratified CV on development rows; scaling is inside each pipeline."
    ]
    for name, model in classifiers.items():
        scores = cross_val_score(model, Xc_dev, yc_dev, cv=cv_class, scoring="accuracy")
        class_scores[name] = scores
        report.append(f"{name}: fold accuracies={np.round(scores, 4).tolist()}, mean={scores.mean():.4f}, std={scores.std():.4f}")
    best_class_name = max(class_scores, key=lambda n: class_scores[n].mean())
    best_class_model = classifiers[best_class_name]
    best_class_model.fit(Xc_dev, yc_dev)
    class_pred = best_class_model.predict(Xc_test)
    report += [
        f"Selected classifier by mean CV accuracy: {best_class_name}",
        f"Held-out accuracy: {accuracy_score(yc_test, class_pred):.4f}",
        "Held-out classification report:",
        classification_report(yc_test, class_pred, target_names=wine.target_names, zero_division=0),
        f"Held-out confusion matrix (rows=true, columns=predicted):\n{confusion_matrix(yc_test, class_pred).tolist()}",
        f"Prediction shape: {class_pred.shape}; allowed predicted classes: {np.unique(class_pred).tolist()}"
    ]

    # REGRESSION: reproducible synthetic delivery-time example.
    rng = np.random.default_rng(RANDOM_STATE)
    n = 120
    distance_km = rng.uniform(1, 30, n)
    traffic_index = rng.uniform(0, 10, n)
    order_items = rng.integers(1, 8, n)
    Xr = np.column_stack([distance_km, traffic_index, order_items])
    noise = rng.normal(0, 2.5, n)
    delivery_minutes = 12 + 2.1 * distance_km + 1.7 * traffic_index + 1.2 * order_items + noise

    Xr_dev, Xr_test, yr_dev, yr_test = train_test_split(
        Xr, delivery_minutes, test_size=0.20, random_state=RANDOM_STATE
    )
    regressors = {
        "Dummy mean baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Polynomial Regression (degree=2)": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False), LinearRegression()
        ),
        "Polynomial Regression (degree=3)": make_pipeline(
            PolynomialFeatures(degree=3, include_bias=False), LinearRegression()
        )
    }
    cv_reg = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    reg_scores = {}
    report += [
        "",
        "2. REGRESSION — SYNTHETIC DELIVERY-TIME DATA",
        "Features: distance (km), traffic index (0–10), and number of order items",
        "Target: delivery time in minutes (continuous numeric value)",
        f"Development rows: {len(Xr_dev)}; held-out test rows: {len(Xr_test)}",
        "Validation: 5-fold CV on development rows; score is negative RMSE (higher is better)."
    ]
    for name, model in regressors.items():
        scores = cross_val_score(model, Xr_dev, yr_dev, cv=cv_reg, scoring="neg_root_mean_squared_error")
        reg_scores[name] = scores
        rmse = -scores
        report.append(f"{name}: fold RMSE={np.round(rmse, 4).tolist()}, mean RMSE={rmse.mean():.4f}, std={rmse.std():.4f}")
    best_reg_name = max(reg_scores, key=lambda n: reg_scores[n].mean())
    best_reg_model = regressors[best_reg_name]
    best_reg_model.fit(Xr_dev, yr_dev)
    reg_pred = best_reg_model.predict(Xr_test)
    report += [
        f"Selected regressor by lowest mean CV RMSE: {best_reg_name}",
        f"Held-out MAE: {mean_absolute_error(yr_test, reg_pred):.4f} minutes",
        f"Held-out RMSE: {mean_squared_error(yr_test, reg_pred) ** 0.5:.4f} minutes",
        f"Held-out R²: {r2_score(yr_test, reg_pred):.4f}",
        f"Prediction shape: {reg_pred.shape}; expected shape: ({len(yr_test)},)",
        f"First five actual/predicted minutes: {list(zip(np.round(yr_test[:5], 2), np.round(reg_pred[:5], 2)))}"
    ]

    # Save actual outputs and a compact CSV-like prediction evidence file.
    report += [
        "",
        "3. OBSERVATIONS AND LIMITATIONS",
        f"- The selected wine classifier was {best_class_name}; its held-out accuracy is reported above.",
        f"- The selected delivery-time regressor was {best_reg_name}; held-out errors are reported above.",
        "- Classification predicts a discrete wine class, while regression estimates a continuous delivery time in minutes.",
        "- Synthetic delivery times follow a deliberately simple formula with random noise; this is not evidence of real courier performance.",
        "- The wine dataset is small and clean compared with many real classification datasets; results may change with different splits.",
        "- Validation scores guide model choice; the held-out test set is used only after selection."
    ]
    result_text = "\n".join(report) + "\n"
    (OUT / "results.txt").write_text(result_text, encoding="utf-8")
    print(result_text)

    with (OUT / "held_out_predictions.csv").open("w", encoding="utf-8") as f:
        f.write("case_id,true_wine_class,predicted_wine_class,true_delivery_minutes,predicted_delivery_minutes\n")
        for i in range(max(len(yc_test), len(yr_test))):
            true_c = int(yc_test[i]) if i < len(yc_test) else ""
            pred_c = int(class_pred[i]) if i < len(class_pred) else ""
            true_r = f"{yr_test[i]:.4f}" if i < len(yr_test) else ""
            pred_r = f"{reg_pred[i]:.4f}" if i < len(reg_pred) else ""
            f.write(f"{i+1},{true_c},{pred_c},{true_r},{pred_r}\n")

    # Validation plot: classifier mean accuracy and regressor mean RMSE.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    cnames = list(class_scores)
    cmeans = [class_scores[k].mean() for k in cnames]
    axes[0].bar(cnames, cmeans)
    axes[0].set_title("Wine classification: CV accuracy")
    axes[0].set_ylabel("Mean accuracy")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=20)
    rnames = list(reg_scores)
    rmeans = [-reg_scores[k].mean() for k in rnames]
    axes[1].bar(rnames, rmeans)
    axes[1].set_title("Delivery regression: CV RMSE")
    axes[1].set_ylabel("Mean RMSE (minutes; lower is better)")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUT / "validation_comparison.png", dpi=160)
    plt.close(fig)

if __name__ == "__main__":
    main()
