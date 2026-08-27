import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    classification_report,
    confusion_matrix
)
import numpy as np

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline


# ============================================================
# 1. LOAD EXCEL DATA
# ============================================================

df = pd.read_excel("Data/Fraud Detection.xlsx")

print("Original dataset:", df.shape)


# ============================================================
# 2. KEEP ONLY VALID LABELS
# ============================================================

df = df[df["isFraud"].isin(["Safe", "Fraud"])].copy()

print("\nAfter removing 'Not reviewed':", df.shape)


# ============================================================
# 3. CREATE TARGET
# ============================================================

df["Fraud_Label"] = df["isFraud"].map({
    "Safe": 0,
    "Fraud": 1
})


# ============================================================
# 4. REMOVE UNNECESSARY / DUPLICATE COLUMNS
# ============================================================

columns_to_drop = [
    "isFraud",
    "isFraud - Copy",
    "Column1",
    "nameOrig",
    "nameDest"
]

df = df.drop(
    columns=[c for c in columns_to_drop if c in df.columns]
)


# ============================================================
# 5. HANDLE DATE
# ============================================================

if "Date of transaction" in df.columns:

    df["Date of transaction"] = pd.to_datetime(
        df["Date of transaction"],
        errors="coerce"
    )

    df["Transaction_Year"] = df["Date of transaction"].dt.year
    df["Transaction_Month"] = df["Date of transaction"].dt.month
    df["Transaction_Day"] = df["Date of transaction"].dt.day

    df = df.drop(columns=["Date of transaction"])


# ============================================================
# 6. REMOVE ROWS WITH MISSING VALUES
# ============================================================

df = df.dropna()

print("\nFinal dataset:", df.shape)


# ============================================================
# 7. FEATURES AND TARGET
# ============================================================

X = df.drop(columns=["Fraud_Label"])
y = df["Fraud_Label"]

print("\nTarget distribution:")
print(y.value_counts())


# ============================================================
# 8. CATEGORICAL / NUMERICAL FEATURES
# ============================================================

categorical_columns = X.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    exclude=["object", "string", "category"]
).columns.tolist()

print("\nCategorical columns:", categorical_columns)
print("Numerical columns:", numerical_columns)


# ============================================================
# 9. PREPROCESSING (RobustScaler added)
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        ),
        (
            "numerical",
            RobustScaler(),          # handles skewness better
            numerical_columns
        )
    ]
)


# ============================================================
# 10. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 11. MODEL COMPARISON
# ============================================================

def evaluate_model(name, pipeline, X_test, y_test, threshold=0.30):
    """Evaluate model with custom threshold for better Recall."""

    proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    print(f"\n{'='*60}")
    print(f"MODEL: {name}  (threshold={threshold})")
    print(f"{'='*60}")
    print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision : {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall    : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1 Score  : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC   : {roc_auc_score(y_test, proba):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return pipeline, y_pred


models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        max_depth=10,
        random_state=42
    ),
    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        n_jobs=-1
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

best_pipeline = None
best_recall = 0
best_name = ""

print("\n" + "="*60)
print("TRAINING & EVALUATING ALL MODELS")
print("="*60)

for name, model in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("model", model)
        ]
    )

    print(f"\nTraining {name}...")
    pipeline.fit(X_train, y_train)

    trained_pipeline, y_pred = evaluate_model(
        name, pipeline, X_test, y_test, threshold=0.30
    )

    current_recall = recall_score(y_test, y_pred, zero_division=0)
    if current_recall > best_recall:
        best_recall = current_recall
        best_pipeline = trained_pipeline
        best_name = name


# ============================================================
# 12. SAVE BEST MODEL (Random Forest)
# ============================================================

# Save Random Forest specifically (used by app.py)
rf_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("model", models["Random Forest"])
    ]
)

rf_pipeline.fit(X_train, y_train)

joblib.dump(rf_pipeline, "models/fraud_model.pkl")

# ============================================================
# 13. SAVE ROC CURVE + CONFUSION MATRIX DATA (for Streamlit charts)
# ============================================================

rf_proba = rf_pipeline.predict_proba(X_test)[:, 1]
rf_pred = (rf_proba >= 0.30).astype(int)

fpr, tpr, _ = roc_curve(y_test, rf_proba)
cm = confusion_matrix(y_test, rf_pred)

rf_metrics = {
    "accuracy": accuracy_score(y_test, rf_pred),
    "precision": precision_score(y_test, rf_pred, zero_division=0),
    "recall": recall_score(y_test, rf_pred, zero_division=0),
    "f1": f1_score(y_test, rf_pred, zero_division=0),
    "roc_auc": roc_auc_score(y_test, rf_proba),
    "threshold": 0.30
}

joblib.dump(
    {
        "fpr": fpr,
        "tpr": tpr,
        "auc": rf_metrics["roc_auc"],
        "confusion_matrix": cm,
        "metrics": rf_metrics
    },
    "models/eval_artifacts.pkl"
)

print(f"\n{'='*60}")
print(f"Best Model by Recall: {best_name}")
print(f"Model saved: models/fraud_model.pkl")
print(f"Eval artifacts saved: models/eval_artifacts.pkl")
print("="*60)
