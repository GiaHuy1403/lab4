"""Nạp và kiểm toán dữ liệu (`src/data_loader.py`) cho LAB04 — Ames House Prices."""
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils import load_config, resolve

EXPECTED_SHAPE = (1460, 81)


def load_housing_dataframe(config: Optional[Dict[str, Any]] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    What: Đọc trực tiếp data/raw/train.csv (Kaggle House Prices — Ames).
    Why: Dữ liệu 100% offline, không phụ thuộc API; thiếu tệp thì báo lỗi kèm hướng dẫn.
    Input: config (Dict) - nếu None sẽ đọc config.yaml.
    Output: (DataFrame gốc, source_info{path, n_rows, n_cols, matches_kaggle_shape}).
    How: pd.read_csv; kiểm tra tồn tại, cột mục tiêu và cột Id.
    """
    config = config or load_config()
    d = config["data"]
    path = resolve(d["raw_path"])
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Không tìm thấy {path}.\nHãy tải 'train.csv' từ "
            "https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data và đặt vào data/raw/train.csv.")
    df = pd.read_csv(path)
    for col in (d["target_column"], d["id_column"]):
        if col not in df.columns:
            raise ValueError(f"Thiếu cột bắt buộc '{col}' trong {path}.")
    return df, {"path": str(d["raw_path"]), "n_rows": int(len(df)), "n_cols": int(df.shape[1]),
                "matches_kaggle_shape": bool(df.shape == EXPECTED_SHAPE)}


def inspect_dataset(df: pd.DataFrame, config: Optional[Dict[str, Any]] = None, target_col: Optional[str] = None) -> Dict[str, Any]:
    """
    What: Kiểm toán toàn vẹn dữ liệu: kích thước, thiếu, trùng lặp, kiểu cột.
    Why: Phát hiện sớm vấn đề chất lượng trước khi EDA/huấn luyện (AC03).
    Input: df, config, target_col (tùy chọn, mặc định lấy từ config).
    Output: Dict báo cáo kiểm toán.
    How: Đếm isna, duplicated, phân loại số/phân loại, liệt kê cột thiếu > ngưỡng.
    """
    config = config or load_config()
    d = config["data"]
    target = target_col or d["target_column"]
    feats = df.drop(columns=[c for c in (target, d["id_column"]) if c in df.columns])
    miss = df.isna().mean().sort_values(ascending=False)
    return {
        "n_samples": int(len(df)), "n_cols": int(df.shape[1]), "n_features": int(feats.shape[1]),
        "n_numeric_features": int(feats.select_dtypes("number").shape[1]),
        "n_categorical_features": int(feats.select_dtypes(exclude="number").shape[1]),
        "target_column": target, "total_missing_values": int(df.isna().sum().sum()),
        "columns_with_missing": int((miss > 0).sum()), "duplicate_records": int(df.duplicated().sum()),
        "columns_over_threshold": miss[miss > d["missing_drop_threshold"]].round(4).to_dict(),
        "target_min": float(df[target].min()), "target_max": float(df[target].max()),
    }


def main(run_id: Optional[str] = None) -> Dict[str, Any]:
    """
    What: Bước 1 của pipeline — nạp dữ liệu và in báo cáo kiểm toán.
    Why: Điểm vào thống nhất cho pipeline.py.
    Input: run_id (str | None).
    Output: Dict audit (có source_info).
    How: load_housing_dataframe -> inspect_dataset -> in kết quả.
    """
    cfg = load_config()
    df, src = load_housing_dataframe(cfg)
    audit = {**inspect_dataset(df, cfg), "source": src}
    print(f"[DATA] {audit['n_samples']} dòng x {audit['n_cols']} cột | {audit['n_numeric_features']} số, "
          f"{audit['n_categorical_features']} phân loại | {audit['total_missing_values']} ô thiếu | {audit['duplicate_records']} trùng lặp")
    return audit
