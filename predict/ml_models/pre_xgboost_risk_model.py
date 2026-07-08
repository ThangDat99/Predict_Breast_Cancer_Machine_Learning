import pandas as pd
import numpy as np
import pickle
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# ── 1. LOAD DATA ────────────────────────────────────────────────────────────
df = pd.read_csv('app/SEER_Breast_Cancer_Dataset_ICR_normalized_2.csv')

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

feature_names = X.columns.tolist()

# ── 2. CHIA 8:2 ────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {X_train.shape[0]} mẫu | Test: {X_test.shape[0]} mẫu")

# ── 3. K-FOLD TRÊN TRAIN ───────────────────────────────────────────────────
kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

acc_list, pre_list, rec_list, f1_list = [], [], [], []

fold = 1

for train_idx, val_idx in kf.split(X_train, y_train):
    print(f"\n🔁 Fold {fold}")

    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

    model = XGBClassifier(
        n_estimators=100,
        max_depth=10,
        learning_rate=0.05,
        objective='multi:softmax',
        num_class=len(np.unique(y)),
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_tr, y_tr)

    y_pred = model.predict(X_val)

    acc = accuracy_score(y_val, y_pred)
    pre = precision_score(y_val, y_pred, average='weighted')
    rec = recall_score(y_val, y_pred, average='weighted')
    f1  = f1_score(y_val, y_pred, average='weighted')

    acc_list.append(acc)
    pre_list.append(pre)
    rec_list.append(rec)
    f1_list.append(f1)

    print(f"Accuracy: {acc:.4f}")
    fold += 1

print("\n===== XGBOOST (CV trên Train) =====")
print(f"Accuracy : {np.mean(acc_list):.4f}")
print(f"Precision: {np.mean(pre_list):.4f}")
print(f"Recall   : {np.mean(rec_list):.4f}")
print(f"F1-score : {np.mean(f1_list):.4f}")

# ── 4. TRAIN FINAL MODEL ────────────────────────────────────────────────────
final_model = XGBClassifier(
    n_estimators=100,
    max_depth=10,
    learning_rate=0.05,
    objective='multi:softmax',
    num_class=len(np.unique(y)),
    eval_metric='mlogloss',
    random_state=42,
    n_jobs=-1
)

final_model.fit(X_train, y_train)

# ── 5. TEST ────────────────────────────────────────────────────────────────
y_pred_test = final_model.predict(X_test)

print("\n===== TEST SET RESULT =====")
print(f"Accuracy : {accuracy_score(y_test, y_pred_test):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_test, average='weighted'):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred_test, average='weighted'):.4f}")
print(f"F1-score : {f1_score(y_test, y_pred_test, average='weighted'):.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_test))

# ── 6. SAVE MODEL ───────────────────────────────────────────────────────────
pickle.dump({
    "model": final_model,
    "features": feature_names
}, open("app/pre_xgboost_risk_model.pkl", "wb"))

print("\nĐã lưu XGBoost!")