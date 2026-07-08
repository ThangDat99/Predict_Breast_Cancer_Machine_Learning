import pandas as pd
import pickle
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

df = pd.read_csv('app/SEER_BreastCancer_normalized.csv')

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

feature_names = X.columns.tolist()

# ── 1. CHIA 8:2 ───────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]} mẫu | Test: {X_test.shape[0]} mẫu")
# ── 2. ĐỊNH NGHĨA MÔ HÌNH ────────────────────────────────────────────────────
dt = DecisionTreeClassifier(max_depth=4, random_state=42)

model = BaggingClassifier(
    estimator=dt,
    n_estimators=200,
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)

# ── 3. K-FOLD TRÊN TẬP TRAIN ─────────────────────────────────────────────────
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

cv_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='accuracy', n_jobs=-1)

print("\n10-Fold CV Results (trên Train Set):")
for i, score in enumerate(cv_scores):
    print(f"  Fold {i+1:>2}: {score:.4f}")
print(f"  Mean : {cv_scores.mean():.4f}")
print(f"  Std  : {cv_scores.std():.4f}")

# ── 4. TRAIN LẠI TRÊN TOÀN BỘ TRAIN SET ─────────────────────────────────────
model.fit(X_train, y_train)

# ── 5. ĐÁNH GIÁ TRÊN TEST SET ────────────────────────────────────────────────
y_pred   = model.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)

print(f"\nTest Accuracy : {test_acc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ── 6. LƯU MODEL ─────────────────────────────────────────────────────────────
pickle.dump(
    {"model": model, "features": feature_names},
    open("app/pre_bagdt_model.pkl", "wb")
)
print("Model đã được lưu → app/pre_bagdt_model.pkl")