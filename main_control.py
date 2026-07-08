from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)


cb_data    = pickle.load(open("app/pre_catboost_model.pkl", "rb"))
bagdt_data = pickle.load(open("app/pre_bagdt_model.pkl", "rb"))
xgb_data   = pickle.load(open("app/pre_xgboost_model.pkl", "rb"))

model_catboost = cb_data["model"]
model_bagdt    = bagdt_data["model"]
model_xgboost  = xgb_data["model"]


cb_risk    = pickle.load(open("app/pre_catboost_risk_model.pkl", "rb"))
bagdt_risk = pickle.load(open("app/pre_bagdt_risk_model.pkl", "rb"))
xgb_risk   = pickle.load(open("app/pre_xgboost_risk_model.pkl", "rb"))

model_cb_risk    = cb_risk["model"]
model_bagdt_risk = bagdt_risk["model"]
model_xgb_risk   = xgb_risk["model"]


COLUMNS_MAIN = [
    'age', 'race', 'marital_status', 't_stage', 'n_stage', '6th_stage',
    'grade', 'a_stage', 'tumor_size', 'estrogen_status', 'progesterone_status',
    'regional_node_examined', 'reginol_node_positive', 'survival_months'
]

COLUMNS_RISK = [
    'survival_months', 'age', 'positive_nodes', 'grade', 'nodes_examined',
    '6th_stage', 'n_stage', 'tumor_size', 'marital_status', 'estrogen_status'
]

NORMALIZE_COLS = ['age', 'tumor_size', 'regional_node_examined', 'survival_months']

RAW_STATS = {
    'age':                   (53.9722,  8.9631),
    'tumor_size':            (30.4737, 21.1197),
    'regional_node_examined':(14.3571,  8.0997),
    'survival_months':       (71.2980, 22.9214),
}

MAPPING = {
    'race':                {'White': 2, 'Black': 0, 'Other': 1},
    'marital_status':      {'Married': 1, 'Single': 3, 'Divorced': 0, 'Widowed': 4, 'Separated': 2},
    't_stage':             {'T1': 0, 'T2': 1, 'T3': 2, 'T4': 3},
    'n_stage':             {'N1': 0, 'N2': 1, 'N3': 2},
    '6th_stage':           {'IIA': 0, 'IIB': 1, 'IIIA': 2, 'IIIB': 3, 'IIIC': 4},
    'grade':               {'1': 3, '2': 0, '3': 1, '4': 2},
    'a_stage':             {'Regional': 1, 'Distant': 0},
    'estrogen_status':     {'Positive': 1, 'Negative': 0},
    'progesterone_status': {'Positive': 1, 'Negative': 0},
}

RISK_MAP = {0: "High", 1: "Intermediate", 2: "Low"}

#SINGLE
def preprocess_single(form_data: dict):
    df = pd.DataFrame([form_data])

    df.columns = df.columns.str.strip().str.lower()

    # Convert numeric
    numeric_all = ['age', 'tumor_size', 'regional_node_examined',
                   'reginol_node_positive', 'survival_months']
    for col in numeric_all:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # Map categorical
    for col, map_dict in MAPPING.items():
        if col in df.columns:
            val = str(df[col].iloc[0]).strip()
            mapped = map_dict.get(val)
            if mapped is None:
                print(f"[WARN] Cột '{col}' giá trị '{val}' không hợp lệ, fillna=0")
                mapped = 0
            df[col] = mapped
        else:
            df[col] = 0

    # Normalize
    for col in NORMALIZE_COLS:
        mean, std = RAW_STATS[col]
        df[col] = (df[col] - mean) / std

    df_main = df[COLUMNS_MAIN].copy()
    df_risk = df.rename(columns={
        'reginol_node_positive': 'positive_nodes',
        'regional_node_examined': 'nodes_examined',
    })[COLUMNS_RISK].copy()

    return df_main, df_risk


#MULTIPLE
def preprocess_multiple(df: pd.DataFrame):
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()

    drop_cols = [c for c in ['id', 'status'] if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # reginol_node_positive giữ nguyên (không normalize)
    df['reginol_node_positive'] = pd.to_numeric(
        df['reginol_node_positive'], errors='coerce').fillna(0)

    df_main = df[COLUMNS_MAIN].copy()
    df_risk = df.rename(columns={
        'reginol_node_positive': 'positive_nodes',
        'regional_node_examined': 'nodes_examined',
    })[COLUMNS_RISK].copy()
    
    return df_main, df_risk

# PREDICT MULTIPLE
def predict_multiple(model, risk_model, df_main, df_risk, model_name, id_col):
    preds = model.predict(df_main)
    predictions = ["Alive" if p == 0 else "Dead" for p in preds]

    risks = []
    for i, pred in enumerate(predictions):
        if pred == "Alive":
            row_risk = df_risk.iloc[[i]]
            risk_pred = risk_model.predict(row_risk)[0]
            risks.append(RISK_MAP.get(int(np.array(risk_pred).flat[0]), "Unknown"))
        else:
            risks.append("-")

    # Ghép kết quả vào DataFrame gốc
    result_df = pd.DataFrame({
        "ID":         id_col,
        "Prediction": predictions,
        "Risk":       risks
    })  

    # Thống kê
    total = len(predictions)
    alive = predictions.count("Alive")
    dead  = predictions.count("Dead")
    high  = risks.count("High")
    inter = risks.count("Intermediate")
    low   = risks.count("Low")

    column_names = result_df.columns.tolist()
    row_data     = result_df.values.tolist()

    return dict(
        model_name=model_name,
        column_names=column_names,
        row_data=row_data,
        total=total, alive=alive, dead=dead,
        high=high, inter=inter, low=low
    )

# ROUTES SINGLE
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/single")
def single():
    return render_template("single.html", prediction=None, risk=None,
                           model_name=None, form_data={}, error=None)

@app.route("/predict", methods=["POST"])
def predict_single():
    model_name = request.form.get("model")

    model_map = {
        "catboost": (model_catboost, model_cb_risk),
        "bagdt":    (model_bagdt,    model_bagdt_risk),
        "xgboost":  (model_xgboost,  model_xgb_risk),
    }

    if model_name not in model_map:
        return render_template("single.html", error="Vui lòng chọn model",
                               prediction=None, risk=None,
                               model_name=None, form_data=request.form)

    required_fields = ['age', 'tumor_size', 'regional_node_examined',
                       'reginol_node_positive', 'survival_months',
                       'race', 'marital_status', 't_stage', 'n_stage',
                       '6th_stage', 'grade']
    for field in required_fields:
        if not request.form.get(field, '').strip():
            return render_template("single.html",
                                   error=f"Vui lòng điền đầy đủ: {field}",
                                   prediction=None, risk=None,
                                   model_name=model_name,
                                   form_data=request.form)

    model, risk_model = model_map[model_name]

    try:
        data = {k: v for k, v in request.form.items() if k != "model"}
        df_main, df_risk = preprocess_single(data)

        y_pred = model.predict(df_main)[0]
        prediction = "Alive" if y_pred == 0 else "Dead"

        risk_text = "-"
        if prediction == "Alive":
            risk_pred = risk_model.predict(df_risk)[0]
            risk_text = RISK_MAP.get(int(np.array(risk_pred).flat[0]), "Unknown")

        return render_template("single.html",
                               prediction=prediction,
                               risk=risk_text,
                               form_data=request.form,
                               model_name=model_name,
                               error=None)
    except Exception as e:
        import traceback
        print("ERROR:", traceback.format_exc())
        return render_template("single.html",
                               error=f"Lỗi dự đoán: {e}",
                               prediction=None, risk=None,
                               model_name=model_name,
                               form_data=request.form)

# ROUTES MULTIPLE
@app.route("/multiple")
def multiple():
    return render_template("multiple.html", row_data=None, model_name=None)

@app.route("/multiple/predict_cb", methods=["POST"])
def predict_multiple_cb():
    return _handle_multiple(model_catboost, model_cb_risk, "CatBoost")

@app.route("/multiple/predict_bagdt", methods=["POST"])
def predict_multiple_bagdt():
    return _handle_multiple(model_bagdt, model_bagdt_risk, "Bagging DT")

@app.route("/multiple/predict_xgb", methods=["POST"])
def predict_multiple_xgb():
    return _handle_multiple(model_xgboost, model_xgb_risk, "XGBoost")

def _handle_multiple(model, risk_model, model_name):
    try:
        file = request.files.get("file")
        if not file or file.filename == "":
            return render_template("multiple.html",
                                   error="Vui lòng upload file CSV",
                                   row_data=None, model_name=model_name)

        df = pd.read_csv(file)
        df.columns = df.columns.str.strip().str.lower()

        # Tách id sau khi đã có df
        id_col = df['id'].tolist() if 'id' in df.columns else list(range(1, len(df)+1))

        df_main, df_risk = preprocess_multiple(df)
        result = predict_multiple(model, risk_model, df_main, df_risk, model_name, id_col)  # ← truyền id_col
        return render_template("multiple.html", **result)

    except Exception as e:
        import traceback
        print("ERROR:", traceback.format_exc())
        return render_template("multiple.html",
                               error=f"Lỗi dự đoán: {e}",
                               row_data=None, model_name=model_name)


if __name__ == "__main__":
    from waitress import serve
    serve(app, host="127.0.0.1", port=8080)