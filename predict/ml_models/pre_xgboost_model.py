import pandas as pd
import pickle
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report

# ── 1. LOAD DATA ────────────────────────────────────────────────────────────
df = pd.read_csv('app/SEER_BreastCancer_normalized.csv')

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

feature_names = X.columns.tolist()

# ── 2. CHIA 8:2 ────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {X_train.shape[0]} mẫu | Test: {X_test.shape[0]} mẫu")

# ── 3. MODEL ───────────────────────────────────────────────────────────────
model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.05,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)

# ── 4. K-FOLD ──────────────────────────────────────────────────────────────
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=skf,
    scoring='accuracy',
    n_jobs=-1
)

print("\n10-Fold CV Results (trên Train Set):")
for i, score in enumerate(cv_scores):
    print(f"  Fold {i+1:>2}: {score:.4f}")

print(f"  Mean : {cv_scores.mean():.4f}")
print(f"  Std  : {cv_scores.std():.4f}")

# ── 5. TRAIN FULL TRAIN SET ────────────────────────────────────────────────
model.fit(X_train, y_train)

# ── 6. TEST ────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)

test_acc = accuracy_score(y_test, y_pred)

print(f"\nTest Accuracy : {test_acc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ── 7. SAVE MODEL ──────────────────────────────────────────────────────────
pickle.dump(
    {"model": model, "features": feature_names},
    open("app/pre_xgboost_model.pkl", "wb")
)

print("Model đã được lưu → app/pre_xgboost_model.pkl")