"""Model Summary kiểu statsmodels (`src/model_summary.py`): AIC/BIC/Log-Likelihood/F/Durbin-Watson/Jarque-Bera,
5-Fold Cross-Validation (không rò rỉ theo từng fold) và Tuning 4 kiến trúc MLP.

Quy ước (ghi rõ để người đọc không hiểu nhầm):
- Thống kê AIC/BIC/HQIC/Log-Likelihood/F/Durbin-Watson/Ljung-Box/Jarque-Bera/Heteroskedasticity được tính trên PHẦN DƯ TẬP TRAIN
  ở thang log1p(SalePrice) — thang mà mô hình được huấn luyện (giả định Gauss hợp lý hơn thang USD).
- Train/Test MSE, RMSE, MAE, MAPE, R² tính trên thang USD (cùng các bảng khác).
- Số tham số: MLP = số trọng số+bias; Linear = hệ số+intercept; Decision Tree/Random Forest = tổng số nút (chỉ để tham khảo).
- Với MLP và cây, số tham số lớn hơn nhiều số mẫu nên AIC/BIC chỉ mang tính tham khảo, không dùng để chọn mô hình.
"""
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold

from src.data_loader import load_housing_dataframe
from src.evaluate import compute_regression_metrics, load_trained_models
from src.model import build_baselines, build_mlp
from src.preprocess import fit_transform_fold, inverse_target, prepare_splits
from src.train import train_mlp
from src.utils import ensure_dir, load_config, load_json, resolve, save_csv, save_json

W = 78


def compute_residual_diagnostics(residuals, n_params: int, n_features: Optional[int] = None, r2: Optional[float] = None) -> Dict[str, float]:
    """
    What: Tính Log-Likelihood, AIC, BIC, HQIC, Durbin-Watson, Ljung-Box (lag 1), Jarque-Bera, Heteroskedasticity, F-statistic.
    Why: Chẩn đoán thống kê phần dư (AC14) cho mọi mô hình theo cùng một bố cục.
    Input: residuals (y - ŷ, thang log1p), n_params (số tham số), n_features & r2 (cho F-statistic và Adj R²).
    Output: Dict các thống kê.
    How: Gauss MLE: LL = -n/2·(ln 2π + ln σ² + 1), σ² = RSS/n; AIC = 2k - 2LL; BIC = k·ln n - 2LL; HQIC = 2k·ln ln n - 2LL;
         DW = Σ(Δe)²/Σe²; Q = n(n+2)ρ₁²/(n-1); JB = n/6·(S² + (K-3)²/4); H = Σe²(1/3 cuối)/Σe²(1/3 đầu).
    """
    e = np.asarray(residuals, float); n = len(e)
    rss = float((e ** 2).sum()); s2 = rss / n
    ll = -n / 2 * (np.log(2 * np.pi) + np.log(s2) + 1)
    k = n_params
    rho1 = float((e[1:] * e[:-1]).sum() / rss); q = n * (n + 2) * rho1 ** 2 / (n - 1)
    skew, kurt = float(stats.skew(e)), float(stats.kurtosis(e, fisher=False))
    jb = n / 6 * (skew ** 2 + (kurt - 3) ** 2 / 4)
    h = n // 3; hh = float((e[-h:] ** 2).sum() / (e[:h] ** 2).sum())
    out = {"No_Observations": n, "No_Parameters": int(k), "Log_Likelihood": float(ll), "AIC": float(2 * k - 2 * ll),
           "BIC": float(k * np.log(n) - 2 * ll), "HQIC": float(2 * k * np.log(np.log(n)) - 2 * ll),
           "Durbin_Watson": float(np.sum(np.diff(e) ** 2) / rss), "Ljung_Box_Q": float(q), "Prob_Q": float(stats.chi2.sf(q, 1)),
           "Jarque_Bera_JB": float(jb), "Prob_JB": float(stats.chi2.sf(jb, 2)), "Heteroskedasticity_H": hh,
           "Prob_H": float(2 * min(stats.f.cdf(hh, h, h), stats.f.sf(hh, h, h))), "Residual_Skew": skew, "Residual_Kurtosis": kurt,
           "Residual_Variance": float(np.var(e, ddof=1))}
    if r2 is not None and n_features:
        p = n_features; f = (r2 / p) / ((1 - r2) / (n - p - 1))
        out.update({"F_Statistic": float(f), "Prob_F": float(stats.f.sf(f, p, n - p - 1)),
                    "Adj_R2": float(1 - (1 - r2) * (n - 1) / (n - p - 1)), "R2_Log_Train": float(r2)})
    return out


def _row(l1, v1, l2, v2) -> str:
    """
    What: Định dạng một dòng hai cột kiểu statsmodels.
    Why: Giữ bố cục Model Summary thống nhất giữa các mô hình.
    Input: l1, v1 (cột trái), l2, v2 (cột phải).
    Output: str rộng ~77 ký tự.
    How: Căn trái nhãn, căn phải giá trị bằng f-string.
    """
    return f"{str(l1):<24}{str(v1):>18}   {str(l2):<20}{str(v2):>12}"


def _block(title: str, intro: List[str], model_name: str, d: Dict[str, float], tr: Dict[str, float], te: Dict[str, float],
           cov: str, middle: List[str], footer_extra: str, n_total: int, n_train: int, n_test: int) -> str:
    """
    What: Ghép khối văn bản Model Summary theo bố cục thống nhất kiểu statsmodels.
    Why: Cả 7 mô hình có cùng cấu trúc để so sánh dễ dàng.
    Input: title, intro, model_name, d (chẩn đoán), tr/te (chỉ số USD), cov, middle (phần riêng từng mô hình), footer_extra, kích thước tập.
    Output: str nhiều dòng.
    How: Ghép tiêu đề, bảng hai cột (_row), phần middle, thống kê phần dư và ghi chú.
    """
    now = datetime.now()
    lines = [f"{title} Model Summary – House Price Prediction", "=" * W,
             "Data: Ames Housing Dataset (data/raw/train.csv)", f"Number of observations: {n_total} (Train: {n_train} | Test: {n_test})"]
    lines += intro + ["=" * W, f"{model_name} Results".center(W), "=" * W,
        _row("Dep. Variable:", "log1p(SalePrice)", "No. Observations:", d["No_Observations"]),
        _row("Model:", model_name[:18], "Log Likelihood:", f"{d['Log_Likelihood']:.3f}"),
        _row("Date:", now.strftime("%a, %d %b %Y"), "AIC:", f"{d['AIC']:.3f}"),
        _row("Time:", now.strftime("%H:%M:%S"), "BIC:", f"{d['BIC']:.3f}"),
        _row("Sample:", f"0 - {d['No_Observations']}", "HQIC:", f"{d['HQIC']:.3f}"),
        _row("Covariance Type:", cov, "Train R² (USD):", f"{tr['R2']:.4f}"),
        _row("Test MSE / RMSE:", f"{te['MSE']:.4g}/{te['RMSE']:.0f}", "Test R² (USD):", f"{te['R2']:.4f}"),
        _row("Test MAE / MAPE:", f"{te['MAE']:.0f}/{te['MAPE']:.2f}%", "F-statistic:", f"{d['F_Statistic']:.3f}"),
        "=" * W] + middle + ["=" * W,
        _row("Ljung-Box (L1) (Q):", f"{d['Ljung_Box_Q']:.2f}", "Jarque-Bera (JB):", f"{d['Jarque_Bera_JB']:.2f}"),
        _row("Prob(Q):", f"{d['Prob_Q']:.2f}", "Prob(JB):", f"{d['Prob_JB']:.2f}"),
        _row("Heteroskedasticity (H):", f"{d['Heteroskedasticity_H']:.2f}", "Skew:", f"{d['Residual_Skew']:.2f}"),
        _row("Prob(H) (two-sided):", f"{d['Prob_H']:.2f}", "Kurtosis:", f"{d['Residual_Kurtosis']:.2f}"),
        _row("Durbin-Watson:", f"{d['Durbin_Watson']:.3f}", "Residual Variance:", f"{d['Residual_Variance']:.5f}"),
        "=" * W, "", "Notes:",
        "[1] Tham số và chỉ số được trích xuất động từ mô hình thực nghiệm (không nhập tay).",
        "[2] AIC/BIC/F/DW/JB tính trên phần dư Train ở thang log1p(SalePrice); Train/Test MSE, RMSE, MAE, MAPE, R² ở thang USD."]
    if footer_extra:
        lines.append(footer_extra)
    lines.append("-" * W)
    return "\n".join(lines)


def _eval_one(name, model, s, cfg, n_params, n_features) -> Dict[str, Any]:
    """
    What: Tính chỉ số Train/Test (USD) và chẩn đoán phần dư (log1p) cho một mô hình.
    Why: Mọi mô hình dùng chung một cách tính để so sánh công bằng.
    Input: name, model, s (prepare_splits), cfg, n_params, n_features.
    Output: Dict {name, train, test, diag}.
    How: predict -> expm1 -> compute_regression_metrics; phần dư log1p -> compute_residual_diagnostics.
    """
    """Tính toàn bộ số liệu phục vụ summary cho một mô hình đã huấn luyện."""
    log_t = s["log_target"]
    p_tr, p_te = model.predict(s["X_train_scaled"]), model.predict(s["X_test_scaled"])
    tr = compute_regression_metrics(s["y_train_usd"], inverse_target(p_tr, log_t))
    te = compute_regression_metrics(s["y_test_usd"], inverse_target(p_te, log_t))
    resid = s["y_train"] - p_tr
    r2_log = 1 - float((resid ** 2).sum() / ((s["y_train"] - s["y_train"].mean()) ** 2).sum())
    d = compute_residual_diagnostics(resid, n_params, n_features, r2_log)
    return {"name": name, "train": tr, "test": te, "diag": d}


def _mlp_text(label: str, model, ev: Dict[str, Any], s, cfg, train_info: Optional[Dict[str, Any]] = None) -> str:
    """
    What: Dựng văn bản Model Summary cho một MLP (kiến trúc, bảng tầng, thống kê trọng số).
    Why: MLP cần bảng tầng và best epoch; mô hình nạp từ tệp không có history nên lấy từ training_metadata.
    Input: label, model, ev (kết quả _eval_one), s, cfg, train_info (best_epoch, epochs_run).
    Output: str.
    How: layer_table() -> _block().
    """
    units = "-".join(str(u) for u in [model.n_features] + model.hidden_units + [1])
    m = cfg["mlp_model"]
    chain = " -> ".join([f"Input({model.n_features})"] + [f"Linear({u}, ReLU)" for u in model.hidden_units] + ["Linear(1, Linear)"])
    mid = [f"{'Layer (type)':<20}{'Shape':>16}{'Act':>8}{'Param #':>9}{'W_mean':>10}{'W_std':>9}{'W_L2Norm':>10}", "-" * W]
    for r in model.layer_table():
        mid.append(f"{r['name']:<20}{r['shape']:>16}{r['act']:>8}{r['params']:>9}{r['w_mean']:>10.4f}{r['w_std']:>9.4f}{r['w_l2']:>10.4f}")
    best_ep = model.best_epoch if model.history else (train_info or {}).get("best_epoch", 0)
    ran = len(model.history) if model.history else (train_info or {}).get("epochs_run", 0)
    mid += ["-" * W, f"Total Trainable Params: {model.n_parameters:,} | Best Epoch: {best_ep}/{ran} (Configured: {m['epochs']})"]
    intro = [f"Architecture: {chain}",
             f"Optimizer: Adam (lr={m['learning_rate']}, l2_lambda={m['l2_lambda']}, dropout={m['dropout_rate']}, batch_size={m['batch_size']})",
             f"Total Parameters: {model.n_parameters:,} | Backend: {type(model).__name__}"]
    return _block(f"Multilayer Perceptron (MLP {units})" if label == "MLP Regression" else f"{label}", intro, f"MLP({len(model.hidden_units)} hidden)", ev["diag"],
                  ev["train"], ev["test"], "Adam Backprop", mid, "", s["info"]["n_total"], s["info"]["n_train"], s["info"]["n_test"])


def _top(names, vals, k=12, title="Feature", col="Value") -> List[str]:
    """
    What: Dựng bảng k phần tử có |giá trị| lớn nhất.
    Why: Hiển thị đặc trưng quan trọng/hệ số lớn trong Model Summary.
    Input: names, vals, k, title, col.
    Output: List[str] các dòng văn bản.
    How: argsort theo -|vals| rồi định dạng cột.
    """
    idx = np.argsort(-np.abs(vals))[:k]
    return [f"{title:<44}{col:>16}", "-" * W] + [f"{names[i][:42]:<44}{vals[i]:>16.5f}" for i in idx]


def build_baseline_text(name: str, est, ev, s, cfg) -> Tuple[str, int]:
    """
    What: Dựng summary cho Linear Regression / Decision Tree / Random Forest (thông tin tham số/cấu trúc thực tế).
    Why: Cùng bố cục với MLP để so sánh.
    Input: name, estimator đã fit, ev (số liệu), s, cfg.
    Output: (text, n_params).
    How: Linear: top hệ số chuẩn hóa; cây: độ sâu, số lá/nút, top độ quan trọng đặc trưng.
    """
    names, i = s["feature_names"], s["info"]
    if name == "Linear Regression":
        k = len(est.coef_) + 1
        mid = [f"Intercept (log1p price): {est.intercept_:.5f}  |  Số hệ số: {len(est.coef_)}",
               "Top 12 hệ số theo |coef| (đặc trưng số đã chuẩn hóa; one-hot nhị phân):"] + _top(names, est.coef_, 12, "Feature", "Coef")
        intro = ["Method: Ordinary Least Squares (sklearn.linear_model.LinearRegression)", f"Total Parameters: {k}"]
        foot = "[3] Cột one-hot cộng lại bằng 1 nên đa cộng tuyến hoàn hảo với intercept: hệ số chỉ có nghĩa tương đối, không dùng để suy diễn nhân quả."
        return _block("Linear Regression (OLS)", intro, "OLS", ev["diag"], ev["train"], ev["test"], "Non-robust", mid, foot,
                      i["n_total"], i["n_train"], i["n_test"]), k
    if name == "Decision Tree":
        t = est.tree_; k = int(t.node_count)
        mid = [f"max_depth (cấu hình/thực tế): {est.max_depth}/{est.get_depth()} | Số lá: {est.get_n_leaves()} | Tổng số nút: {k}",
               "Top 12 độ quan trọng đặc trưng (Gini/MSE reduction):"] + _top(names, est.feature_importances_, 12, "Feature", "Importance")
        intro = [f"Method: CART (max_depth={est.max_depth}, min_samples_split={est.min_samples_split}, min_samples_leaf={est.min_samples_leaf})",
                 f"Total Parameters (nút): {k}"]
        return _block("Decision Tree Regression (CART)", intro, "DecisionTree", ev["diag"], ev["train"], ev["test"], "Greedy Split", mid, "",
                      i["n_total"], i["n_train"], i["n_test"]), k
    k = int(sum(e.tree_.node_count for e in est.estimators_))
    mid = [f"n_estimators: {len(est.estimators_)} | max_features: {est.max_features} (thực tế {est.estimators_[0].max_features}) | "
           f"độ sâu TB: {np.mean([e.get_depth() for e in est.estimators_]):.1f}", f"Tổng số nút của cả rừng: {k:,}",
           "Top 12 độ quan trọng đặc trưng (trung bình các cây):"] + _top(names, est.feature_importances_, 12, "Feature", "Importance")
    intro = [f"Method: Random Forest (n_estimators={est.n_estimators}, max_depth={est.max_depth}, max_features='{est.max_features}')",
             f"Total Parameters (nút của cả rừng): {k:,}"]
    return _block("Random Forest Regression (Ensemble)", intro, "RandomForest", ev["diag"], ev["train"], ev["test"], "Bagging (bootstrap)", mid, "",
                  i["n_total"], i["n_train"], i["n_test"]), k


def _cv_row(vals: List[Dict[str, float]], times: List[float]) -> Dict[str, float]:
    """
    What: Gộp chỉ số của các fold thành thống kê CV (mean/std/max).
    Why: Tạo một dòng kfold_cross_validation.csv cho mỗi mô hình.
    Input: vals (chỉ số từng fold), times (giây huấn luyện từng fold).
    Output: Dict các cột CV_*.
    How: numpy mean/std/max trên từng chỉ số.
    """
    g = lambda k: np.array([v[k] for v in vals])
    return {"CV_MSE_Mean": g("MSE").mean(), "CV_MSE_Std": g("MSE").std(), "CV_RMSE_Mean": g("RMSE").mean(), "CV_MAE_Mean": g("MAE").mean(),
            "CV_MAPE_Mean": g("MAPE").mean(), "CV_R2_Mean": g("R2").mean(), "CV_R2_Std": g("R2").std(),
            "CV_Max_Error_Mean": g("Max_Error").mean(), "CV_Max_Error_Max": g("Max_Error").max(),
            "CV_Train_Time_Mean_Sec": float(np.mean(times)), "CV_Train_Time_Total_Sec": float(np.sum(times)),
            "CV_RMSLE_Mean": g("RMSLE").mean(), "CV_RMSLE_Std": g("RMSLE").std()}


def run_kfold_and_architecture_tuning(cfg: Dict[str, Any], s: Dict[str, Any], main_model) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    """
    What: 5-Fold CV cho 4 mô hình + 3 biến thể MLP và Tuning 4 kiến trúc — chỉ trên tập Train.
    Why: Ước lượng độ ổn định và so sánh kiến trúc mà không dùng Test để chọn (AC05, AC14).
    Input: cfg, s (prepare_splits), main_model (MLP baseline đã huấn luyện).
    Output: (kfold_df, tuning_df, models, fold_error_df) với models = {nhãn kiến trúc: MLP đã huấn luyện trên Train_sub}.
    How: Mỗi fold: fit_transform_fold (imputer/scaler/encoder riêng) -> huấn luyện -> đổi về USD -> chỉ số.
         MLP mỗi fold dùng 15% cuối của fold-train làm Validation cho EarlyStopping.
         Bảng tuning: Train_MSE/Val_MSE/Test_* chỉ để BÁO CÁO; tiêu chí so sánh chính là CV (không chọn theo Test).
    """
    tc, log_t, seed = cfg["tuning_and_cv"], s["log_target"], cfg["data"]["random_state"]
    base_units = [l["units"] for l in cfg["mlp_model"]["hidden_layers"]]
    archs = tc["candidate_architectures"]
    X_raw, y_log, y_usd = s["X_train_raw"], s["y_train"], s["y_train_usd"]
    cv: Dict[str, List[Dict[str, float]]] = {}; cvt: Dict[str, List[float]] = {}
    kf = KFold(tc["k_folds"], shuffle=True, random_state=seed)
    err_rows: List[Dict[str, Any]] = []

    def _rec(model_key, fold_no, va_idx, y_true, y_pred):
        """
        What: Ghi lại R², Max Error và mẫu sai nhiều nhất của một fold.
        Why: Giải thích độ biến thiên CV (kfold_error_analysis.csv).
        Input: model_key, fold_no, va_idx (chỉ số validation), y_true, y_pred (USD).
        Output: None (thêm dòng vào err_rows).
        How: argmax |y - ŷ|, tra cứu dòng gốc và GrLivArea.
        """
        e = np.abs(y_true - y_pred); j = int(np.argmax(e)); row = X_raw.iloc[va_idx[j]]
        from sklearn.metrics import r2_score
        err_rows.append({"Model": model_key, "Fold": fold_no, "Fold_R2": r2_score(y_true, y_pred), "Max_Error": e[j], "Worst_Row_Index": int(X_raw.index[va_idx[j]]),
                         "Worst_GrLivArea": row.get("GrLivArea", np.nan), "Worst_Actual": y_true[j], "Worst_Pred": y_pred[j]})

    for fold_no, (tr, va) in enumerate(kf.split(X_raw), 1):
        Xtr, Xva = fit_transform_fold(X_raw.iloc[tr], X_raw.iloc[va], cfg)
        ytr, yva = y_log[tr], y_usd[va]
        for name, est in build_baselines(cfg).items():
            t0 = time.perf_counter(); est.fit(Xtr, ytr); dt = time.perf_counter() - t0
            pu = inverse_target(est.predict(Xva), log_t); _rec(name, fold_no, va, yva, pu)
            cv.setdefault(name, []).append(compute_regression_metrics(yva, pu)); cvt.setdefault(name, []).append(dt)
        n = int(len(Xtr) * 0.85)
        for a in archs:
            key = "MLP Regression" if a["hidden_units"] == base_units else a["name"]
            t0 = time.perf_counter()
            m, *_ = train_mlp(Xtr[:n], ytr[:n], Xtr[n:], ytr[n:], cfg, a["hidden_units"], tc["cv_epochs"]); dt = time.perf_counter() - t0
            pu = inverse_target(m.predict(Xva), log_t); _rec(key, fold_no, va, yva, pu)
            cv.setdefault(key, []).append(compute_regression_metrics(yva, pu)); cvt.setdefault(key, []).append(dt)
    kfold = pd.DataFrame([{"Model": n, "K_Folds": tc["k_folds"], **_cv_row(cv[n], cvt[n])} for n in ["MLP Regression", "Linear Regression", "Decision Tree", "Random Forest"]])
    kfold = kfold.sort_values("CV_R2_Mean", ascending=False).reset_index(drop=True)

    rows, models = [], {}
    n_in = s["X_train_sub"].shape[1]
    for a in archs:
        label = f"{a['name']} ({n_in}->{'->'.join(str(u) for u in a['hidden_units'])}->1)"
        if a["hidden_units"] == base_units:
            m = main_model
        else:
            m, *_ = train_mlp(s["X_train_sub"], s["y_train_sub"], s["X_val_scaled"], s["y_val"], cfg, a["hidden_units"])
        models[label] = m
        tr_m = compute_regression_metrics(s["y_train_sub_usd"], inverse_target(m.predict(s["X_train_sub"]), log_t))
        va_m = compute_regression_metrics(s["y_val_usd"], inverse_target(m.predict(s["X_val_scaled"]), log_t))
        te_m = compute_regression_metrics(s["y_test_usd"], inverse_target(m.predict(s["X_test_scaled"]), log_t))
        key = "MLP Regression" if a["hidden_units"] == base_units else a["name"]
        cvr = _cv_row(cv[key], cvt[key])
        rows.append({"Architecture": label, "Hidden_Units": str(a["hidden_units"]), "Total_Params": m.n_parameters,
                     "Train_MSE": tr_m["MSE"], "Val_MSE": va_m["MSE"], "Test_MSE": te_m["MSE"], "Test_RMSE": te_m["RMSE"],
                     "Test_MAE": te_m["MAE"], "Test_MAPE": te_m["MAPE"], "Test_R2": te_m["R2"], "Test_RMSLE": te_m["RMSLE"],
                     "CV_R2_Mean": cvr["CV_R2_Mean"], "CV_RMSLE_Mean": cvr["CV_RMSLE_Mean"]})
    return kfold.round(4), pd.DataFrame(rows).round(4), models, pd.DataFrame(err_rows).round(4)


def main(run_id: Optional[str] = None) -> Dict[str, Any]:
    """
    What: Sinh Model Summary (CSV/TXT/JSON + docs/Model_Summary.md), 5-Fold CV và Tuning kiến trúc.
    Why: Cung cấp chẩn đoán thống kê và đối sánh kiến trúc (AC14).
    Input: run_id.
    Output: Dict {summary, kfold, tuning, models}.
    How: Nạp mô hình -> _eval_one cho 4 mô hình + 3 biến thể MLP -> ghép văn bản -> lưu tệp.
    """
    cfg = load_config(); df, _ = load_housing_dataframe(cfg); s = prepare_splits(df, cfg)
    models = load_trained_models(cfg); main_mlp = models["MLP Regression"]
    kfold, tuning, arch_models, fold_err = run_kfold_and_architecture_tuning(cfg, s, main_mlp)
    n_feat = s["X_train_scaled"].shape[1]
    texts: Dict[str, str] = {}; recs: List[Dict[str, Any]] = []

    def add(label, text, ev):
        """
        What: Lưu văn bản summary và một dòng model_summary.csv của một mô hình.
        Why: Gom mọi mô hình vào cùng bảng/CSV/JSON.
        Input: label, text, ev (kết quả _eval_one).
        Output: None.
        How: Cập nhật dict texts và danh sách recs.
        """
        texts[label] = text
        d, tr, te = ev["diag"], ev["train"], ev["test"]
        recs.append({"Run_ID": run_id, "Model": label, "No_Observations_Train": d["No_Observations"], "No_Parameters": d["No_Parameters"],
                     "Log_Likelihood": d["Log_Likelihood"], "AIC": d["AIC"], "BIC": d["BIC"], "HQIC": d["HQIC"], "F_Statistic": d["F_Statistic"],
                     "Prob_F": d["Prob_F"], "Train_MSE": tr["MSE"], "Train_RMSE": tr["RMSE"], "Train_MAE": tr["MAE"], "Train_MAPE": tr["MAPE"],
                     "Train_R2": tr["R2"], "Adj_R2": d["Adj_R2"], "Test_MSE": te["MSE"], "Test_RMSE": te["RMSE"], "Test_MAE": te["MAE"],
                     "Test_MAPE": te["MAPE"], "Test_R2": te["R2"], "Durbin_Watson": d["Durbin_Watson"], "Ljung_Box_Q": d["Ljung_Box_Q"],
                     "Prob_Q": d["Prob_Q"], "Jarque_Bera_JB": d["Jarque_Bera_JB"], "Prob_JB": d["Prob_JB"],
                     "Heteroskedasticity_H": d["Heteroskedasticity_H"], "Prob_H": d["Prob_H"], "Residual_Skew": d["Residual_Skew"],
                     "Residual_Kurtosis": d["Residual_Kurtosis"], "Residual_Variance": d["Residual_Variance"], "R2_Log_Train": d["R2_Log_Train"]})

    ev = _eval_one("MLP Regression", main_mlp, s, cfg, main_mlp.n_parameters, n_feat); add("MLP Regression", _mlp_text("MLP Regression", main_mlp, ev, s, cfg, load_json(resolve("models/training_metadata.json"))["training"]), ev)
    for name in ("Linear Regression", "Decision Tree", "Random Forest"):
        est = models[name]
        k0 = (len(est.coef_) + 1) if name == "Linear Regression" else (int(est.tree_.node_count) if name == "Decision Tree" else int(sum(e.tree_.node_count for e in est.estimators_)))
        ev = _eval_one(name, est, s, cfg, k0, n_feat); text, _ = build_baseline_text(name, est, ev, s, cfg); add(name, text, ev)
    base_units = [l["units"] for l in cfg["mlp_model"]["hidden_layers"]]
    for label, m in arch_models.items():
        if m is main_mlp:
            continue
        ev = _eval_one(label, m, s, cfg, m.n_parameters, n_feat); add(label, _mlp_text(label, m, ev, s, cfg), ev)

    ensure_dir(resolve("reports/metrics")); ensure_dir(resolve("docs"))
    summ = pd.DataFrame(recs)
    save_csv(summ.round(4), resolve("reports/metrics/model_summary.csv"))
    save_json({r["Model"]: {k: v for k, v in r.items() if k not in ("Model",)} for r in recs}, resolve("reports/metrics/model_summary.json"))
    save_csv(kfold, resolve("reports/metrics/kfold_cross_validation.csv")); save_csv(tuning, resolve("reports/metrics/mlp_architecture_tuning.csv"))
    save_csv(fold_err, resolve("reports/metrics/kfold_error_analysis.csv"))

    kt = ["K-Fold Cross-Validation & MLP Architecture Tuning Summary", "=" * W,
          f"1. {cfg['tuning_and_cv']['k_folds']}-FOLD CROSS-VALIDATION RESULTS ({len(s['X_train_raw'])} mẫu Train, imputer/scaler/encoder fit riêng từng fold)", "-" * W,
          kfold.to_string(index=False), "=" * W, "2. MLP ARCHITECTURE & HYPERPARAMETER TUNING COMPARISON", "-" * W, tuning.to_string(index=False), "=" * W,
          "Ghi chú: Train_MSE/Val_MSE/Test_* của bảng tuning chỉ để báo cáo; so sánh kiến trúc dựa trên CV_R2_Mean / CV_RMSLE_Mean (không chọn theo Test)."]
    full = "\n\n".join(list(texts.values()) + ["\n".join(kt)])
    (resolve("reports/metrics/model_summary.txt")).write_text(full, encoding="utf-8")
    md = ["# THỐNG KÊ CHI TIẾT TOÀN BỘ MÔ HÌNH (COMPREHENSIVE MODEL SUMMARY)", "",
          "Tài liệu này được trích xuất tự động 100% theo **một bố cục thống nhất kiểu `statsmodels`** từ trọng số, hệ số hồi quy, cấu trúc cây và phần dư thực tế của toàn bộ mô hình "
          f"(4 mô hình chủ chốt + các biến thể kiến trúc MLP) trong lần chạy `{run_id}`. Quy ước tính toán: xem docstring đầu `src/model_summary.py` "
          "(thống kê AIC/BIC/F/DW/JB trên phần dư Train thang `log1p(SalePrice)`; MSE/RMSE/MAE/MAPE/R² thang USD; AIC/BIC của MLP và cây chỉ mang tính tham khảo vì số tham số lớn hơn số mẫu).", ""]
    for i, (label, text) in enumerate(texts.items(), 1):
        md += [f"## {i}. {label} Summary", "```text", text, "```", ""]
    md += [f"## {len(texts) + 1}. K-Fold Cross-Validation & Architecture Comparison Summary", "```text", "\n".join(kt), "```", ""]
    resolve("docs/Model_Summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[MODEL_SUMMARY] {len(texts)} mô hình, 5-Fold CV, tuning {len(tuning)} kiến trúc -> reports/metrics/model_summary.* & docs/Model_Summary.md")
    return {"summary": summ, "kfold": kfold, "tuning": tuning, "fold_error": fold_err, "models": arch_models, "texts": texts}
