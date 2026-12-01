"""Tiền xử lý chống Data Leakage (`src/preprocess.py`) cho LAB04.

Thứ tự bắt buộc: Chia Train/Test -> fit bộ biến đổi CHỈ trên Train -> tách Validation từ Train đã biến đổi.
"""
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import load_housing_dataframe
from src.utils import ensure_dir, load_config, resolve, save_json


def build_preprocessor(X_train: pd.DataFrame, config: Optional[Dict[str, Any]] = None) -> ColumnTransformer:
    """
    What: Tạo ColumnTransformer: số -> median + StandardScaler; phân loại -> điền "None" + One-Hot.
    Why: Ames có cả cột số lẫn phân loại và nhiều giá trị thiếu (khác Boston chỉ có số).
    Input: X_train (DataFrame) - chỉ dùng để xác định kiểu cột; config (tùy chọn).
    Output: ColumnTransformer CHƯA fit.
    How: select_dtypes để tách cột; OneHotEncoder(handle_unknown="ignore") để an toàn với nhãn lạ ở Test.
         Ames: NA ở cột phân loại nghĩa là "không có" (không hồ bơi/hàng rào/hầm...), KHÔNG phải thiếu ngẫu nhiên.
    """
    p = (config or load_config()).get("preprocessing", {})
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler(with_mean=p.get("with_mean", True), with_std=p.get("with_std", True)))])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="None")),
                         ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])


def verify_no_data_leakage(preprocessor: ColumnTransformer, n_train: int) -> Dict[str, Any]:
    """
    What: Xác minh bộ chuẩn hóa chỉ "nhìn thấy" các mẫu Train.
    Why: Bằng chứng kỹ thuật cho AC04 (Anti-Data-Leakage).
    Input: preprocessor đã fit, n_train.
    Output: Dict {scaler_samples_seen, n_train, leakage_free_verified}.
    How: So StandardScaler.n_samples_seen_ với số mẫu Train.
    """
    seen = int(preprocessor.named_transformers_["num"].named_steps["sc"].n_samples_seen_)
    return {"scaler_samples_seen": seen, "n_train": int(n_train), "leakage_free_verified": bool(seen == n_train)}


def prepare_splits(df: pd.DataFrame, config: Dict[str, Any]) -> Dict[str, Any]:
    """
    What: Chia Train/Test 80/20, fit preprocessor trên Train, tách Validation 20% của Train.
    Why: Chống rò rỉ dữ liệu; khóa kín Test tới bước đánh giá cuối (AC04, AC05).
    Input: df (DataFrame gốc), config.
    Output: Dict gồm mảng X/y các tập, dữ liệu thô Train/Test (cho CV theo fold), preprocessor, tên đặc trưng, thông tin xác minh.
    How: (1) bỏ Id; (2) train_test_split; (3) bỏ cột SỐ thiếu > ngưỡng (tính trên TRAIN);
         (4) fit_transform(Train), transform(Test); (5) y -> log1p nếu log_target; (6) split Validation.
    """
    d = config["data"]
    target, seed = d["target_column"], d["random_state"]
    X = df.drop(columns=[target] + ([d["id_column"]] if d.get("id_column") in df.columns else []))
    y = df[target].astype(float)
    X_tr_raw, X_te_raw, y_tr_usd, y_te_usd = train_test_split(X, y, test_size=d["test_size"], random_state=seed)

    miss = X_tr_raw.select_dtypes(include="number").isna().mean()
    drop_cols = miss[miss > d["missing_drop_threshold"]].index.tolist()
    X_tr_raw, X_te_raw = X_tr_raw.drop(columns=drop_cols), X_te_raw.drop(columns=drop_cols)

    pre = build_preprocessor(X_tr_raw, config)
    X_train_scaled = pre.fit_transform(X_tr_raw)
    X_test_scaled = pre.transform(X_te_raw)

    log_t = bool(d.get("log_target", True))
    to_model = (lambda v: np.log1p(v)) if log_t else (lambda v: v)
    y_train, y_test = to_model(y_tr_usd.values), to_model(y_te_usd.values)

    X_sub, X_val, y_sub, y_val, y_sub_usd, y_val_usd = train_test_split(
        X_train_scaled, y_train, y_tr_usd.values, test_size=d["validation_split"], random_state=seed)
    feature_names = [n.split("__", 1)[1] for n in pre.get_feature_names_out().tolist()]
    leak = verify_no_data_leakage(pre, len(X_tr_raw))
    return {
        "X_train_scaled": X_train_scaled, "X_test_scaled": X_test_scaled, "X_train_sub": X_sub, "X_val_scaled": X_val,
        "y_train": y_train, "y_test": y_test, "y_train_sub": y_sub, "y_val": y_val,
        "y_train_usd": y_tr_usd.values, "y_test_usd": y_te_usd.values, "y_train_sub_usd": y_sub_usd, "y_val_usd": y_val_usd,
        "test_index": y_te_usd.index.values, "train_index": y_tr_usd.index.values,
        "X_train_raw": X_tr_raw, "X_test_raw": X_te_raw,
        "preprocessor": pre, "feature_names": feature_names, "dropped_columns": drop_cols, "log_target": log_t,
        "info": {"n_total": int(len(df)), "n_train": int(len(X_tr_raw)), "n_test": int(len(X_te_raw)),
                 "n_train_sub": int(len(X_sub)), "n_val": int(len(X_val)),
                 "n_raw_features": int(X_tr_raw.shape[1]), "n_features_after_encoding": int(X_train_scaled.shape[1]),
                 "n_numeric_features": int(X_tr_raw.select_dtypes("number").shape[1]),
                 "n_categorical_features": int(X_tr_raw.select_dtypes(exclude="number").shape[1]),
                 "dropped_columns": drop_cols, "log_target": log_t, "test_size": d["test_size"],
                 "validation_split": d["validation_split"], "random_state": seed, **leak},
    }


def fit_transform_fold(X_tr_raw: pd.DataFrame, X_va_raw: pd.DataFrame, config: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    What: Fit bộ biến đổi chỉ trên phần Train của một fold rồi transform phần Validation của fold đó.
    Why: K-Fold CV không rò rỉ: mỗi fold có imputer/scaler/encoder riêng ("leak-free per-fold scaling").
    Input: X_tr_raw, X_va_raw (DataFrame thô), config.
    Output: (X_tr_scaled, X_va_scaled).
    How: build_preprocessor(X_tr_raw).fit_transform / transform.
    """
    pre = build_preprocessor(X_tr_raw, config)
    return pre.fit_transform(X_tr_raw), pre.transform(X_va_raw)


def inverse_target(y_model: np.ndarray, log_target: bool) -> np.ndarray:
    """
    What: Đưa dự đoán từ thang mô hình (log1p) về USD.
    Why: Báo cáo MSE/RMSE/MAE/MAPE bằng đơn vị USD dễ diễn giải.
    Input: y_model (ndarray), log_target (bool).
    Output: ndarray USD.
    How: expm1 nếu log_target, ngược lại giữ nguyên.
    """
    return np.expm1(y_model) if log_target else np.asarray(y_model)


def main(run_id: Optional[str] = None) -> Dict[str, Any]:
    """
    What: Bước tiền xử lý của pipeline — lưu preprocessor, các tập đã chuẩn hóa và siêu dữ liệu.
    Why: Cho train/evaluate/inference dùng lại đúng bộ biến đổi đã fit trên Train.
    Input: run_id.
    Output: Dict info (kích thước tập, leakage_free_verified).
    How: prepare_splits -> joblib.dump(preprocessor) -> np.save các tập -> save_json(info, scaler_statistics).
    """
    cfg = load_config()
    df, _ = load_housing_dataframe(cfg)
    s = prepare_splits(df, cfg)
    ensure_dir(resolve("models")); out = ensure_dir(resolve(cfg["data"]["processed_dir"]))
    joblib.dump(s["preprocessor"], resolve("models/preprocessor.pkl"))
    for k in ("X_train_scaled", "X_train_sub", "X_val_scaled", "X_test_scaled", "y_train", "y_train_sub", "y_val", "y_test"):
        np.save(out / f"{k}.npy", s[k])
    sc = s["preprocessor"].named_transformers_["num"].named_steps["sc"]
    num_cols = s["X_train_raw"].select_dtypes("number").columns.tolist()
    save_json({"columns": num_cols, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
               "n_samples_seen": int(sc.n_samples_seen_)}, out / "scaler_statistics.json")
    save_json(s["info"], out / "preprocess_info.json")
    save_json(s["feature_names"], out / "feature_names.json")
    i = s["info"]
    print(f"[PREPROCESS] Train={i['n_train']} (sub={i['n_train_sub']}, val={i['n_val']}) | Test={i['n_test']} | "
          f"{i['n_features_after_encoding']} đặc trưng sau One-Hot | leakage_free={i['leakage_free_verified']}")
    return s["info"]
