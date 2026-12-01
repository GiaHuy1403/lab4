"""Đánh giá (`src/evaluate.py`): MSE, RMSE, MAE, MAPE, R², Max Error trên Train/Test + Model Summary + 5-Fold CV + Tuning."""
import time
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_loader import load_housing_dataframe
from src.model import get_backend_info, load_mlp
from src.preprocess import inverse_target, prepare_splits
from src.tracking import append_experiment_log
from src.train import MODEL_FILES
from src.utils import ensure_dir, load_config, load_json, resolve, save_csv, save_json

MODEL_ORDER = ["MLP Regression", "Linear Regression", "Decision Tree", "Random Forest"]
METRIC_KEYS = ["MSE", "RMSE", "MAE", "MAPE", "R2", "Max_Error"]


def compute_regression_metrics(y_true, y_pred) -> Dict[str, float]:
    """
    What: Tính MSE, RMSE, MAE, MAPE (%), R², Max Error (USD) và RMSLE (chỉ số chính của cuộc thi Kaggle).
    Why: Hệ thống 5 chỉ số chuẩn hồi quy (AC09) + RMSLE đo sai số tương đối cho dữ liệu giá nhà lệch phải.
    Input: y_true, y_pred (ndarray USD).
    Output: Dict chỉ số.
    How: sklearn.metrics + MAPE thủ công; RMSLE = RMSE của log1p(y) (dự đoán kẹp >= 0).
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mse = mean_squared_error(y_true, y_pred)
    return {"MSE": float(mse), "RMSE": float(np.sqrt(mse)), "MAE": float(mean_absolute_error(y_true, y_pred)),
            "MAPE": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100), "R2": float(r2_score(y_true, y_pred)),
            "Max_Error": float(np.max(np.abs(y_true - y_pred))),
            "RMSLE": float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(np.clip(y_pred, 0, None)))))}


def load_trained_models(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    What: Nạp 4 mô hình đã huấn luyện từ models/.
    Why: Đánh giá/suy luận không cần huấn luyện lại.
    Input: config.
    Output: Dict tên -> mô hình (MLP trước).
    How: load_mlp + joblib.load cho 3 baseline.
    """
    out = {"MLP Regression": load_mlp(config)}
    for name, rel in MODEL_FILES.items():
        out[name] = joblib.load(resolve(rel))
    return out


def predict_house_price(raw_rows: pd.DataFrame, config: Optional[Dict[str, Any]] = None, model_name: str = "MLP Regression") -> np.ndarray:
    """
    What: Suy luận giá nhà (USD) từ dữ liệu THÔ (chưa chuẩn hóa) của một hoặc nhiều căn nhà.
    Why: Giai đoạn Inference — dùng đúng preprocessor đã fit trên Train.
    Input: raw_rows (DataFrame có các cột đặc trưng gốc), config, model_name.
    Output: ndarray giá dự đoán (USD).
    How: preprocessor.pkl.transform -> model.predict -> expm1.
    """
    config = config or load_config()
    pre = joblib.load(resolve("models/preprocessor.pkl"))
    model = load_trained_models(config)[model_name]
    return inverse_target(model.predict(pre.transform(raw_rows)), config["data"].get("log_target", True))


def _timed_predict(model, X):
    """
    What: Gọi model.predict và đo thời gian dự đoán.
    Why: Báo cáo Prediction_Time_Sec của từng mô hình.
    Input: model, X (ndarray).
    Output: (dự đoán, số giây).
    How: time.perf_counter trước/sau lời gọi predict.
    """
    t0 = time.perf_counter(); p = model.predict(X); return p, time.perf_counter() - t0


def main(run_id: Optional[str] = None) -> Dict[str, Any]:
    """
    What: Bước đánh giá của pipeline (Train/Test + Model Summary + K-Fold + Tuning + biểu đồ).
    Why: Sinh toàn bộ số liệu trong reports/metrics/ từ lần chạy thật (Quy tắc 5: không bịa kết quả).
    Input: run_id.
    Output: Dict kết quả (run_id, test_metrics, train_metrics, best_models, saved_files, saved_figures, duration_seconds).
    How: Nạp mô hình -> metric Train/Test (USD) -> predictions -> model_summary.main -> biểu đồ -> experiment log -> JSON.
    """
    from src import model_summary, visualize
    t_start = time.perf_counter()
    cfg = load_config(); log_t = cfg["data"].get("log_target", True)
    df, _ = load_housing_dataframe(cfg)
    s = prepare_splits(df, cfg)
    models = load_trained_models(cfg)
    meta = load_json(resolve("models/training_metadata.json"))
    tt = meta["training_time_seconds"]
    ensure_dir(resolve("reports/metrics")); ensure_dir(resolve("reports/predictions"))

    rows, preds_test = [], {}
    for name in MODEL_ORDER:
        for ds, X, y_usd in (("Train", s["X_train_scaled"], s["y_train_usd"]), ("Test", s["X_test_scaled"], s["y_test_usd"])):
            p, dt = _timed_predict(models[name], X)
            usd = inverse_target(p, log_t)
            if ds == "Test":
                preds_test[name] = usd
            rows.append({"Run_ID": run_id, "Model": name, "Dataset": ds, **compute_regression_metrics(y_usd, usd),
                         "Training_Time_Sec": tt[name], "Prediction_Time_Sec": round(dt, 6)})
    allm = pd.DataFrame(rows)
    cols = ["Model", "Dataset"] + METRIC_KEYS + ["Training_Time_Sec", "Prediction_Time_Sec", "RMSLE"]
    test_df = allm[allm.Dataset == "Test"][cols].round(4).reset_index(drop=True)
    train_df = allm[allm.Dataset == "Train"][cols].round(4).reset_index(drop=True)
    save_csv(test_df, resolve("reports/metrics/test_metrics_comparison.csv"))
    ms = allm[["Run_ID", "Model", "Dataset"] + METRIC_KEYS + ["Training_Time_Sec", "Prediction_Time_Sec", "RMSLE"]].round(4)
    for rel in ("reports/metrics/metrics_summary.csv", "reports/metrics_summary.csv"):
        save_csv(ms, resolve(rel))

    pred = pd.DataFrame({"Sample_Index": np.arange(len(s["y_test_usd"])), "Actual_SalePrice": s["y_test_usd"]})
    for n in MODEL_ORDER:
        k = n.replace(" ", "_"); e = s["y_test_usd"] - preds_test[n]
        pred[f"Pred_{k}"], pred[f"Residual_{k}"] = preds_test[n], e
        pred[f"AbsError_{k}"], pred[f"APE_Pct_{k}"] = np.abs(e), np.abs(e) / s["y_test_usd"] * 100
    pred = pred.round(4)
    save_csv(pred, resolve(f"reports/predictions/test_predictions_{run_id}.csv"))
    save_csv(pred, resolve("reports/predictions/test_predictions_latest.csv"))

    best = {}
    for key, col, fn in (("best_by_mse", "MSE", min), ("best_by_rmse", "RMSE", min), ("best_by_mae", "MAE", min),
                         ("best_by_mape", "MAPE", min), ("best_by_r2", "R2", max), ("best_by_rmsle", "RMSLE", min)):
        r = test_df.loc[test_df[col].idxmin() if fn is min else test_df[col].idxmax()]
        best[key] = {"model": r["Model"], "value": float(r[col])}

    ms_out = model_summary.main(run_id)          # Model Summary + 5-Fold CV + Tuning (+ docs/Model_Summary.md)
    figs = visualize.plot_evaluation_figures(run_id, s, test_df, preds_test, ms_out, meta, cfg)

    shape = f"{len(df)}x{df.shape[1]}"
    hyper = {"MLP Regression": {k: cfg["mlp_model"][k] for k in ("architecture_name", "hidden_layers", "learning_rate", "l2_lambda", "dropout_rate", "batch_size", "epochs")},
             **{"Linear Regression": cfg["baseline_models"]["linear_regression"], "Decision Tree": cfg["baseline_models"]["decision_tree"],
                "Random Forest": cfg["baseline_models"]["random_forest"]}}
    for _, r in test_df.iterrows():
        append_experiment_log(run_id, cfg["data"]["dataset_name"], shape, r["Model"], hyper[r["Model"]], r["Training_Time_Sec"],
                              {"MSE": r["MSE"], "RMSE": r["RMSE"], "MAE": r["MAE"], "MAPE": r["MAPE"], "R2": r["R2"]})

    saved_files = [f"reports/metrics/{f}" for f in ("metrics_summary.csv", "test_metrics_comparison.csv", "kfold_cross_validation.csv",
                                                     "mlp_architecture_tuning.csv", "kfold_error_analysis.csv", "model_summary.csv", "model_summary.json", "model_summary.txt")] + \
                  [f"reports/predictions/test_predictions_{run_id}.csv", "reports/predictions/test_predictions_latest.csv", "docs/Model_Summary.md"]
    result = {"run_id": run_id, "test_samples": int(len(s["y_test_usd"])), "train_samples": int(len(s["y_train_usd"])),
              "test_metrics": {r.Model: {k: r[k] for k in METRIC_KEYS + ["Training_Time_Sec", "Prediction_Time_Sec", "RMSLE"]} for _, r in test_df.iterrows()},
              "train_metrics": {r.Model: {k: r[k] for k in METRIC_KEYS + ["Training_Time_Sec", "Prediction_Time_Sec", "RMSLE"]} for _, r in train_df.iterrows()},
              "best_models": best, "saved_files": saved_files, "saved_figures": figs,
              "duration_seconds": round(time.perf_counter() - t_start, 4)}
    save_json(result, resolve(f"reports/metrics/evaluation_{run_id}.json"))
    save_json(result, resolve("reports/metrics/evaluation_latest.json"))
    print("\n[EVAL] Kết quả trên tập Test (USD):\n" + test_df.drop(columns=["Dataset"]).to_string(index=False))
    print("\n[EVAL] 5-Fold CV:\n" + ms_out["kfold"][["Model", "CV_RMSE_Mean", "CV_MAE_Mean", "CV_R2_Mean", "CV_R2_Std", "CV_RMSLE_Mean"]].to_string(index=False))
    print("\n[EVAL] Tuning kiến trúc MLP:\n" + ms_out["tuning"][["Architecture", "Total_Params", "Val_MSE", "Test_RMSE", "Test_R2", "CV_R2_Mean"]].to_string(index=False))
    return {k: result[k] for k in ("test_samples", "train_samples", "best_models", "duration_seconds")}
