"""EDA (`src/eda.py`): thống kê mô tả, tương quan Pearson, kiểm toán ngoại lai IQR/Z-Score và 4 biểu đồ EDA."""
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.data_loader import inspect_dataset, load_housing_dataframe
from src.utils import ensure_dir, load_config, resolve, save_csv, save_json


def outlier_audit(df: pd.DataFrame, cols) -> pd.DataFrame:
    """
    What: Kiểm toán ngoại lai theo IQR (1.5x) và |Z| > 3 cho các cột số.
    Why: Ames có ngoại lai nổi tiếng (GrLivArea > 4000 nhưng giá thấp); chỉ ghi nhận, KHÔNG xóa dòng.
    Input: df, cols.
    Output: DataFrame (Feature, Q1, Q3, IQR, Lower_Bound, Upper_Bound, IQR_Outlier_Count, IQR_Outlier_Pct, ZScore_gt3_Count).
    How: Q1/Q3 và z-score thủ công.
    """
    rows = []
    for c in cols:
        x = df[c].dropna(); q1, q3 = x.quantile([.25, .75]); iqr = q3 - q1; lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_iqr = int(((x < lo) | (x > hi)).sum()); z = (x - x.mean()) / (x.std() or 1)
        rows.append({"Feature": c, "Q1": q1, "Q3": q3, "IQR": iqr, "Lower_Bound": lo, "Upper_Bound": hi, "IQR_Outlier_Count": n_iqr,
                     "IQR_Outlier_Pct": round(n_iqr / len(x) * 100, 2), "ZScore_gt3_Count": int((z.abs() > 3).sum())})
    return pd.DataFrame(rows).round(4)


def main(run_id: Optional[str] = None) -> Dict[str, Any]:
    """
    What: Bước EDA của pipeline.
    Why: Hiểu dữ liệu trước khi mô hình hóa (độ lệch SalePrice, thiếu dữ liệu, tương quan, ngoại lai).
    Input: run_id.
    Output: Dict tóm tắt EDA (eda_summary).
    How: Lưu CSV/JSON vào reports/metrics và 4 biểu đồ vào reports/figures (+ thư mục run).
    """
    from src import visualize
    cfg = load_config(); d = cfg["data"]; t = d["target_column"]
    df, _ = load_housing_dataframe(cfg); info = inspect_dataset(df, cfg)
    met = ensure_dir(resolve("reports/metrics"))
    num = df.drop(columns=[d["id_column"]]).select_dtypes("number")

    desc = num.describe().T; desc["skewness"] = num.skew(); save_csv(desc.round(4), met / "eda_descriptive_statistics.csv", index=True)
    save_csv(num.corr().round(4), met / "eda_correlation_matrix.csv", index=True)
    outl = outlier_audit(df, num.columns); save_csv(outl, met / "eda_outlier_analysis.csv")
    corr = num.corr()[t].drop(t).sort_values(ascending=False)
    miss = df.isna().sum()[lambda x: x > 0].sort_values(ascending=False)
    gr = df[(df["GrLivArea"] > 4000)][["GrLivArea", t]] if "GrLivArea" in df else pd.DataFrame()
    summary = {"dataset_name": d["dataset_name"], **{k: info[k] for k in ("n_samples", "n_features", "n_numeric_features", "n_categorical_features")},
               "target_column": t, "total_missing_values": info["total_missing_values"], "columns_with_missing": info["columns_with_missing"],
               "duplicate_records": info["duplicate_records"], "target_summary": df[t].describe().round(4).to_dict(),
               "target_skew": float(df[t].skew()), "target_log_skew": float(np.log1p(df[t]).skew()),
               "correlation_with_target": corr.round(4).to_dict(), "columns_over_threshold": info["columns_over_threshold"],
               "missing_by_column": {k: int(v) for k, v in miss.items()},
               "grlivarea_gt_4000": gr.to_dict(orient="records")}
    summary["saved_figures"] = visualize.plot_eda_figures(run_id, df, cfg)
    save_json(summary, met / "eda_summary.json")
    print(f"[EDA] skew({t})={summary['target_skew']:.2f} -> log1p: {summary['target_log_skew']:.2f} | top r: {list(corr.abs().sort_values(ascending=False).index[:5])}")
    return {k: summary[k] for k in ("n_samples", "n_features", "target_skew", "target_log_skew", "saved_figures")}
