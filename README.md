# Week 3 — Compare Simple Predictors

## Purpose and limitations
This mini-lab compares supervised learning algorithms for two different target types. Wine classification predicts one of three discrete categories. Delivery-time regression estimates a continuous number of minutes. The exercise demonstrates a repeatable model-selection workflow; it does not identify a universally best algorithm or establish real-world delivery performance.

## Plan
- **Classification input:** scikit-learn's built-in Wine dataset, with 13 numeric features and a three-class target.
- **Regression input:** 120 reproducibly generated fictional rows with distance, traffic index, and item count as features; delivery minutes are the numeric target.
- **Expected output:** cross-validation scores for multiple models, a selected model for each task, held-out metrics, prediction-shape checks, a comparison plot, and test evidence.
- **Order:** load/generate data; create development and held-out splits; compare models using cross-validation on development data; select by the stated metric; fit the selected model on all development rows; evaluate once on held-out rows; save outputs.
- **Dependencies:** Python 3.10+, NumPy, scikit-learn, and Matplotlib. The Wine dataset is bundled with scikit-learn; no network download is needed.

## Data provenance
The classification data comes from `sklearn.datasets.load_wine`, a dataset distributed with scikit-learn. The regression data is synthetic and generated in the script using NumPy's seeded random generator (`random_state=42`); it is not collected from a store or courier service.

## Environment setup
Create a virtual environment (recommended):

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
python -m pip install -r requirements.txt
```

## Execution
From this folder, run:

```bash
python compare_predictors.py
```

A successful run prints the cross-validation and held-out results, then creates:
- `outputs/results.txt` — actual run report and metrics
- `outputs/held_out_predictions.csv` — actual labels and predictions for held-out rows
- `outputs/validation_comparison.png` — visual comparison of validation scores
- `outputs/test_report.txt` — test cases with expected and actual behavior

## Method

### Classification
The Wine dataset contains numeric chemical measurements and three wine-class labels. The data is split into development and held-out test partitions with stratification. Logistic Regression, K-Nearest Neighbors (`k=5`), and RBF-kernel SVM are compared using five-fold stratified cross-validation on development data. Standardization is placed inside each pipeline to avoid leaking validation-fold information. The model with the highest mean validation accuracy is refit on the complete development partition and evaluated on the held-out test partition.

### Regression
A deterministic synthetic delivery dataset is created from distance, traffic, and order-item count, with random noise. Dummy mean, Linear Regression, and degree-2 and degree-3 polynomial regression are compared using five-fold cross-validation on the development partition. The lowest mean validation RMSE selects the model. It is then refit on the development partition and evaluated on held-out rows using MAE, RMSE, and R-squared.

## Testing and evidence
The script records split sizes and uses the same held-out rows when evaluating the selected models. The test report checks prediction shapes, class membership, finite regression predictions, and a boundary case with a single input row. It also records an empty-input rejection check.

## Interpretation
Classification produces a category because the target is a class label. Regression produces a numeric estimate because delivery time is measured on a continuous scale. Validation is used for model choice; held-out results are reserved for the final evaluation. A lower regression RMSE indicates smaller typical prediction errors on this test sample, while higher classification accuracy indicates more correctly classified test examples.

## Limitations
The Wine dataset is small and may not represent future data. The synthetic regression target is generated from a simple formula, so its performance is not evidence about actual delivery operations. Results depend on the random split and the selected features. A real deployment would require representative, permissioned operational data and monitoring.
