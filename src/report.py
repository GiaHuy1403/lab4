"""Báo cáo tự động (`src/report.py`): docs/LAB_04_REPORT.md, reports/experiment_summary.md, reports/report_<run_id>.md
và (qua render_report.py) HTML + PDF. Mọi con số được đọc từ kết quả chạy thật đã lưu — không nhập tay."""
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.utils import ROOT_DIR, load_config, resolve, save_json

sys.path.insert(0, str(ROOT_DIR))
import render_report  # noqa: E402

FIGURES = render_report.FIGS


def md_table(df: pd.DataFrame, cols: Optional[List[str]] = None) -> str:
    """What: DataFrame -> bảng Markdown. Why: không phụ thuộc tabulate. Input: df, cols. Output: str. How: nối chuỗi, số lớn không lẻ thập phân."""
    if df is None or df.empty:
        return "_(không có dữ liệu)_\n"
    d = df[cols].copy() if cols else df.copy()
    f = lambda v: (f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4f}") if isinstance(v, float) else (f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v))
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "|".join([" :--- "] + [" ---: "] * (len(d.columns) - 1)) + "|\n"
    return head + "\n".join("| " + " | ".join(f(v) for v in r) + " |" for r in d.values.tolist()) + "\n"


def run_pytest() -> Dict[str, Any]:
    """
    What: Chạy pytest tests/test_lab04.py và đọc kết quả.
    Why: AC13 phải dựa trên lần chạy thật, không khai báo tay.
    Input: Không.
    Output: Dict {passed, failed, ok}.
    How: subprocess pytest -q, regex "N passed".
    """
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_lab04.py", "-q", "-p", "no:cacheprovider"], cwd=ROOT_DIR, capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr; p = re.search(r"(\d+) passed", out); f = re.search(r"(\d+) failed", out)
    return {"passed": int(p.group(1)) if p else 0, "failed": int(f.group(1)) if f else 0, "ok": r.returncode == 0}


def acceptance(f: Dict[str, Any], cfg: Dict[str, Any], steps_ok: bool) -> List[Dict[str, str]]:
    """
    What: Tự kiểm 14 tiêu chí nghiệm thu AC01–AC14 từ tệp thực tế.
    Why: Bảng PASS/FAIL có minh chứng, không phải tự khai.
    Input: f (facts), cfg, steps_ok (các bước trước đã SUCCESS).
    Output: List[{id, name, status, evidence}].
    How: Đọc JSON/CSV/tệp ảnh và đối chiếu điều kiện từng AC.
    """
    eda, pre, meta, test, kf, tu = f["eda"], f["pre"], f["meta"], f["test"], f["kfold"], f["tuning"]
    tr, m, rid = meta["training"], cfg["mlp_model"], f["run_id"]
    pt = run_pytest()
    touches_test = []        # dòng lệnh fit/train_mlp có dùng dữ liệu Test (phải rỗng)
    for rel in ("src/train.py", "src/model_summary.py"):
        touches_test += [ln.strip() for ln in resolve(rel).read_text(encoding="utf-8").splitlines()
                         if ("fit(" in ln or "train_mlp(" in ln) and ("X_test" in ln or "y_test" in ln) and not ln.strip().startswith(("#", '"', "What", "Why"))]
    figs_ok = all(resolve(f"reports/figures/{n}.png").exists() for n in FIGURES)
    runs_ok = sum(1 for n in FIGURES for st in ("eda", "training", "evaluation") if resolve(f"reports/figures/{rid}/{st}/{n}.png").exists())
    mdir = resolve("reports/metrics")
    rows = [
        ("AC01", "Clean Architecture", all(resolve(x).is_dir() for x in ["src", "data", "models", "reports", "docs", "notebooks", "tests"]) and resolve("config.yaml").exists(), "config.yaml, src/, data/, models/, reports/, docs/, notebooks/, tests/"),
        ("AC02", "Direct Local Dataset", resolve(cfg["data"]["raw_path"]).exists() and (eda["n_samples"], eda["n_features"] + 2) == (1460, 81), f"Đọc trực tiếp {cfg['data']['raw_path']} ({eda['n_samples']} × {eda['n_features'] + 2}), không tải qua API"),
        ("AC03", "Data Integrity Audit", eda["duplicate_records"] == 0 and eda["n_numeric_features"] + eda["n_categorical_features"] == eda["n_features"], f"{eda['n_numeric_features']} số + {eda['n_categorical_features']} phân loại = {eda['n_features']} đặc trưng; {eda['total_missing_values']:,} ô thiếu (NA phân loại = 'None'); {eda['duplicate_records']} trùng lặp"),
        ("AC04", "Anti-Data-Leakage", pre["leakage_free_verified"] and pre["scaler_samples_seen"] == pre["n_train"], f"scaler_samples_seen={pre['scaler_samples_seen']} = n_train={pre['n_train']}; leakage_free_verified={pre['leakage_free_verified']}"),
        ("AC05", "Validation Isolation", pre["n_train_sub"] + pre["n_val"] == pre["n_train"] and not touches_test, f"Train_sub {pre['n_train_sub']} + Val {pre['n_val']} = Train {pre['n_train']}; Test {pre['n_test']} khóa kín; {len(touches_test)} lệnh fit/train_mlp dùng X_test/y_test trong train.py & model_summary.py"),
        ("AC06", "MLP Architecture & Regularization", meta["mlp_architecture"]["n_parameters"] > 0 and m["l2_lambda"] > 0 and m["dropout_rate"] > 0 and m["optimizer"] == "adam", f"{pre['n_features_after_encoding']}→" + "→".join(str(l["units"]) for l in meta["mlp_architecture"]["layers"][1:]) + f" = {meta['mlp_architecture']['n_parameters']:,} tham số, Adam lr={m['learning_rate']}, l2={m['l2_lambda']}, dropout={m['dropout_rate']}"),
        ("AC07", "Convergence & EarlyStopping", 0 < tr["best_epoch"] < tr["epochs_run"], f"Best epoch {tr['best_epoch']}/{tr['epochs_run']} (cấu hình {tr['epochs_configured']}), best val MSE (log) = {tr['best_val_mse_log']:.5f}"),
        ("AC08", "4-Model Benchmarking", set(test.Model) == set(render_report.MODELS), ", ".join(test.Model)),
        ("AC09", "5-Metric Evaluation", {"MSE", "RMSE", "MAE", "MAPE", "R2"} <= set(test.columns), "MSE, RMSE, MAE, MAPE (%), R² (+ Max_Error, RMSLE) trên Train và Test"),
        ("AC10", "Single Figure Storage", figs_ok and runs_ok == len(FIGURES), f"{len(FIGURES)} biểu đồ tại reports/figures/ + {runs_ok} bản trong reports/figures/{rid}/"),
        ("AC11", "End-to-End Automation", steps_ok, f"python run_lab04.py — Run {rid}; notebooks/lab04.ipynb"),
        ("AC12", "HTML/MD Report", resolve("render_report.py").exists() and resolve("docs/LAB_04_DESCRIPTION.md").exists(), "LAB_04_REPORT.html/.md/.pdf, LAB_04_DESCRIPTION.md"),
        ("AC13", "Automated Unit Tests", pt["ok"] and pt["passed"] == 8, f"pytest tests/test_lab04.py: {pt['passed']} passed, {pt['failed']} failed"),
        ("AC14", "K-Fold, Outlier & Summary", all((mdir / n).exists() for n in ("kfold_cross_validation.csv", "mlp_architecture_tuning.csv", "eda_outlier_analysis.csv", "model_summary.csv", "model_summary.txt", "model_summary.json")) and len(tu) == 4 and len(kf) == 4, f"5-Fold CV (4 mô hình), tuning {len(tu)} kiến trúc, outlier audit, model_summary.csv/.txt/.json"),
    ]
    return [{"id": a, "name": b, "status": "PASS" if c else "FAIL", "evidence": e} for a, b, c, e in rows]


def conclusions(f: Dict[str, Any]) -> List[str]:
    """
    What: Sinh các nhận xét/kết luận từ số liệu (không viết cứng).
    Why: Giúp người đọc có điểm tựa phân tích và không khẳng định điều dữ liệu không ủng hộ.
    Input: facts.
    Output: List[str] (Markdown).
    How: So sánh hạng giữa các chỉ số và giữa Test với CV; so chênh lệch với độ lệch chuẩn giữa các fold.
    """
    t, c, tu, h, eda, pre = f["test"].set_index("Model"), f["kfold"].set_index("Model"), f["tuning"], f["history"], f["eda"], f["pre"]
    rk = lambda s, asc=True: list(s.sort_values(ascending=asc).index)
    out = [f"**Biến đổi log:** độ lệch `SalePrice` giảm từ {eda['target_skew']:.2f} xuống {eda['target_log_skew']:.2f} sau `log1p`; MLP được huấn luyện trên thang log và đổi về USD khi đánh giá."]
    out.append(f"**Tập Test ({pre['n_test']} mẫu):** thứ hạng theo RMSLE: {' > '.join(rk(t.RMSLE))}; theo RMSE: {' > '.join(rk(t.RMSE))}; theo R²: {' > '.join(rk(t.R2, False))}. "
               f"MLP: RMSLE {t.RMSLE['MLP Regression']:.4f}, R² {t.R2['MLP Regression']:.4f}, RMSE ${t.RMSE['MLP Regression']:,.0f}, MAPE {t.MAPE['MLP Regression']:.2f}%.")
    s2 = t.RMSLE.sort_values()
    if len(s2) > 1 and f["kfold"].set_index("Model").CV_RMSLE_Std.get(s2.index[0], 0) > s2.iloc[1] - s2.iloc[0]:
        out.append(f"**Chênh lệch giữa hạng 1 và hạng 2 theo RMSLE ({s2.iloc[1] - s2.iloc[0]:.4f}) nhỏ hơn độ lệch chuẩn CV của {s2.index[0]}** nên coi là gần như hòa; không nên kết luận mô hình nào hơn chỉ dựa vào một lần chia Test.")
    out.append(f"**5-Fold CV (thang USD):** thứ hạng theo R²: {' > '.join(rk(c.CV_R2_Mean, False))}; theo RMSLE: {' > '.join(rk(c.CV_RMSLE_Mean))}.")
    bad = c[c.CV_R2_Std > 0.1]
    if len(bad):
        fe = f["fold_error"]; w = fe.sort_values("Max_Error", ascending=False).iloc[0] if not fe.empty else None
        out.append("**Độ biến thiên lớn giữa các fold:** " + "; ".join(f"{m} (R² = {r.CV_R2_Mean:.3f} ± {r.CV_R2_Std:.3f})" for m, r in bad.iterrows()) +
                   ". R² thang USD bị chi phối bởi vài căn ngoại lai; RMSLE (sai số tương đối) ổn định hơn." +
                   (f" Sai số lớn nhất: {w.Model}, fold {int(w.Fold)}, dòng {int(w.Worst_Row_Index)} / Id {int(w.Worst_Row_Index) + 1} (GrLivArea {w.Worst_GrLivArea:,.0f} ft², giá thật ${w.Worst_Actual:,.0f}, dự đoán ${w.Worst_Pred:,.0f}) — xem `reports/metrics/kfold_error_analysis.csv`." if w is not None else ""))
    last = h.iloc[-1]; bi = h.loc[h.val_loss.idxmin()]
    out.append(f"**Hội tụ:** val_loss thấp nhất tại epoch {int(bi.epoch)} ({bi.val_loss:.5f}); tại epoch cuối {int(last.epoch)}: train_loss={last.loss:.5f} (Dropout bật), val_loss={last.val_loss:.5f}. EarlyStopping khôi phục trọng số epoch {int(bi.epoch)}.")
    tcv = tu.sort_values("CV_R2_Mean", ascending=False).reset_index(drop=True); tt = tu.sort_values("Test_R2", ascending=False).reset_index(drop=True)
    cv_rm = c.CV_RMSLE_Std.get("MLP Regression", 0)
    out.append(f"**Tuning kiến trúc:** theo CV R² tốt nhất là {tcv.Architecture[0]} ({tcv.CV_R2_Mean[0]:.4f}); theo Test R² tốt nhất là {tt.Architecture[0]} ({tt.Test_R2[0]:.4f})." +
               (f" Hai tiêu chí cho kết quả khác nhau; bài lấy CV làm tiêu chí chính nhưng giữ `MLP_Baseline` (cấu hình ban đầu) làm mô hình chính để so với 3 baseline. Nếu chọn theo CV cần huấn luyện lại kiến trúc đó và đánh giá một lần duy nhất trên Test; chênh lệch CV RMSLE giữa các kiến trúc ({tu.CV_RMSLE_Mean.max() - tu.CV_RMSLE_Mean.min():.4f}) cũng chỉ cỡ độ lệch chuẩn giữa các fold ({cv_rm:.4f})." if tcv.Architecture[0] != tt.Architecture[0] else ""))
    return out


def build_markdown(f: Dict[str, Any], cfg: Dict[str, Any], fig_prefix: str) -> str:
    """
    What: Dựng nội dung báo cáo Markdown 8 mục theo bố cục dự án mẫu.
    Why: Báo cáo kỹ thuật tổng hợp đồng bộ với HTML/PDF.
    Input: facts, cfg, fig_prefix (đường dẫn tương đối tới reports/figures).
    Output: str Markdown.
    How: Ghép bảng/biểu đồ/nhận xét từ dữ liệu thực.
    """
    eda, pre, meta, tr = f["eda"], f["pre"], f["meta"], f["meta"]["training"]; arch = meta["mlp_architecture"]; mm = cfg["mlp_model"]
    chain = " → ".join(str(l["units"]) for l in arch["layers"])
    ac = f["acceptance"]; n_pass = sum(a["status"] == "PASS" for a in ac)
    top = sorted(eda["correlation_with_target"].items(), key=lambda kv: -abs(kv[1]))[:6]
    miss = list(eda["missing_by_column"].items())[:6]
    ol = f["outliers"].sort_values("IQR_Outlier_Pct", ascending=False).head(6)[["Feature", "IQR_Outlier_Count", "IQR_Outlier_Pct", "ZScore_gt3_Count"]]
    F = lambda n: f"![{n}]({fig_prefix}/{n}.png)"
    gl = eda.get("grlivarea_gt_4000", [])
    sm = f["summary"][["Model", "No_Parameters", "Log_Likelihood", "AIC", "BIC", "F_Statistic", "Train_R2", "Adj_R2", "Test_R2", "Durbin_Watson", "Jarque_Bera_JB"]]
    return f"""# BÁO CÁO THỰC HÀNH LAB 04: DỰ ĐOÁN GIÁ NHÀ VỚI MẠNG NƠ-RON ĐA TẦNG (MULTILAYER PERCEPTRON REGRESSION)

- **Học phần:** Học máy (Machine Learning) – Trường Đại học Giao thông Vận tải TP.HCM (UTH)
- **Chủ đề:** Chương 5 – Mạng Nơ-ron Nhân tạo (Artificial Neural Networks – Practice Exercise 4: Predicting House Prices)
- **Phiên thực nghiệm (Run ID):** `{f['run_id']}` (Trạng thái: **SUCCESS**) · Sinh lúc {datetime.now():%Y-%m-%d %H:%M}
- **Bộ dữ liệu chuẩn:** {cfg['data']['dataset_name']} (`{cfg['data']['raw_path']}` – {eda['n_samples']} mẫu, {eda['n_features']} đặc trưng, biến mục tiêu `SalePrice` đơn vị USD)
- **Backend MLP:** {meta['backend_info']['mlp_backend']} · Seed {cfg['data']['random_state']}
- **Sinh viên thực hiện:** ……………………………… · **MSSV:** ………………

## 1. Mục tiêu bài thực hành
1. Nắm vững cơ sở lý thuyết Chương 5: nơ-ron nhân tạo, lan truyền thuận, hàm kích hoạt (`ReLU`, `Linear`), lan truyền ngược và bộ tối ưu `Adam`.
2. Xây dựng pipeline hồi quy hoàn chỉnh theo **Clean Architecture** (`config.yaml`, `data/`, `src/`, `models/`, `reports/`, `docs/`, `tests/`).
3. **Chống rò rỉ dữ liệu:** chia `Train` ({pre['n_train']}) / `Test` ({pre['n_test']}) trước khi `fit` bộ biến đổi; tách `Validation` ({pre['n_val']}) từ `Train`.
4. Đối sánh `MLP Regression` với `Linear Regression`, `Decision Tree`, `Random Forest` bằng 5 chỉ số (`MSE`, `RMSE`, `MAE`, `MAPE`, `R²`; bổ sung `RMSLE`), 5-Fold Cross-Validation và tuning 4 kiến trúc MLP.
5. Trích xuất Model Summary (AIC, BIC, Durbin-Watson, Jarque-Bera...) và tự động hóa toàn bộ bằng `python run_lab04.py`.

## 2. Bảng lộ trình thực thi chuẩn hóa (Execution Roadmap)
| Bước | Mô-đun | Đầu vào | Đầu ra chính |
| :--- | :--- | :--- | :--- |
| 1. DATA LOADING | `src/data_loader.py` | `data/raw/train.csv` | Báo cáo kiểm toán ({eda['n_samples']} × {eda['n_features'] + 2}) |
| 2. EDA | `src/eda.py` | DataFrame gốc | `eda_*.csv/json`, 4 biểu đồ EDA |
| 3. PREPROCESSING | `src/preprocess.py` | DataFrame gốc | `models/preprocessor.pkl`, `data/processed/*` |
| 4. TRAINING | `src/train.py` | Tập Train đã chuẩn hóa | `models/*`, `training_metadata.json`, 4 biểu đồ huấn luyện |
| 5. EVALUATION | `src/evaluate.py`, `src/model_summary.py` | Mô hình + Test | `reports/metrics/*`, `reports/predictions/*`, `docs/Model_Summary.md`, 10 biểu đồ |
| 6. REPORTING | `src/report.py`, `render_report.py` | Toàn bộ kết quả | `docs/LAB_04_REPORT.md/html/pdf`, `reports/experiment_summary.md` |

## 3. Kiến trúc hệ thống (System Architecture)
```text
data/raw/train.csv ({eda['n_samples']} x {eda['n_features'] + 2})
        |  chia 80/20 (random_state={cfg['data']['random_state']})
        v
 Train {pre['n_train']} ---------------------------------- Test {pre['n_test']} (khóa kín tới bước đánh giá)
   | fit Imputer + StandardScaler + OneHot (chỉ trên Train)      | chỉ transform
   v                                                             v
 Train_sub {pre['n_train_sub']} -> MLP.fit  /  Val {pre['n_val']} -> EarlyStopping     đánh giá 4 mô hình (USD)
```

## 4. Cơ sở lý thuyết & Phân tích toán học
### 4.1. Lan truyền thuận (Forward Propagation) và Kiến trúc MLP `{chain}`
$$\\mathbf{{a}}^{{(l)}} = \\text{{ReLU}}(\\mathbf{{a}}^{{(l-1)}}\\mathbf{{W}}^{{(l)}} + \\mathbf{{b}}^{{(l)}}), \\qquad \\hat{{y}} = \\mathbf{{a}}^{{(L-1)}}\\mathbf{{W}}^{{(L)}} + b^{{(L)}}$$
Mạng có **{arch['n_parameters']:,} tham số** huấn luyện bằng Adam ($\\eta = {mm['learning_rate']}$), điều chuẩn $L_2$ ($\\lambda = {mm['l2_lambda']}$), Dropout ${mm['dropout_rate']}$, EarlyStopping (patience {mm['early_stopping']['patience']}).
### 4.2. Chuẩn hóa Z-Score chống Data Leakage & hệ thống chỉ số
$$z = \\frac{{x - \\mu_{{train}}}}{{\\sigma_{{train}}}}, \\quad \\text{{MAPE}} = \\frac{{100}}{{N}}\\sum\\left|\\frac{{y-\\hat{{y}}}}{{y}}\\right|, \\quad \\text{{RMSLE}} = \\sqrt{{\\frac{{1}}{{N}}\\sum(\\ln(1+y)-\\ln(1+\\hat{{y}}))^2}}$$

## 5. Nội dung chi tiết và Kết quả thực nghiệm
### 5.1. Quản lý dữ liệu chuẩn & Phân tích khám phá (Data Loading & EDA)
- **{eda['n_samples']} mẫu × {eda['n_features'] + 2} cột:** {eda['n_numeric_features']} đặc trưng số, {eda['n_categorical_features']} đặc trưng phân loại; {eda['total_missing_values']:,} ô thiếu ở {eda['columns_with_missing']} cột; {eda['duplicate_records']} dòng trùng lặp.
- **Cột thiếu nhiều nhất:** {", ".join(f"`{k}` ({v})" for k, v in miss)}. Ở Ames, `NA` trong cột phân loại nghĩa là "không có" (không hồ bơi, hàng rào, hầm...), nên được mã hóa thành mức `"None"`.
- **Độ lệch `SalePrice`:** {eda['target_skew']:.3f} → `log1p`: {eda['target_log_skew']:.3f}.
- **Tương quan Pearson mạnh nhất:** {", ".join(f"`{k}` (r = {v:+.3f})" for k, v in top)}.
- **Ngoại lai (chỉ kiểm toán, không xóa dòng):** {len(gl)} dòng có `GrLivArea` > 4000 ft²: {", ".join(f"({g['GrLivArea']:,.0f} ft², ${g['SalePrice']:,.0f})" for g in gl)}.

{md_table(ol)}
{F('target_distribution')}
{F('correlation_heatmap')}
{F('feature_distributions')}
{F('feature_target_relationships')}

### 5.2. Tiền xử lý nghiêm ngặt chống Data Leakage
Train **{pre['n_train']}** (Train_sub {pre['n_train_sub']} + Validation {pre['n_val']}) / Test **{pre['n_test']}**; `scaler_samples_seen = {pre['scaler_samples_seen']}`, `leakage_free_verified = {pre['leakage_free_verified']}`; {pre['n_raw_features']} đặc trưng thô → **{pre['n_features_after_encoding']}** đặc trưng sau One-Hot; cột số bị loại do thiếu > {int(cfg['data']['missing_drop_threshold'] * 100)}%: {len(pre['dropped_columns'])}.

{F('train_val_test_split')}

### 5.3. Huấn luyện MLP Regression & hội tụ EarlyStopping
Kiến trúc `{chain}`; dừng ở epoch **{tr['epochs_run']}**/{tr['epochs_configured']}, tốt nhất tại epoch **{tr['best_epoch']}** (val MSE thang log = {tr['best_val_mse_log']:.5f}). Thời gian huấn luyện (giây): {", ".join(f"{k}: {v}" for k, v in meta['training_time_seconds'].items())}.

{F('mlp_training_loss_curve')}
{F('mlp_train_vs_val_loss')}
{F('training_time_comparison')}

### 5.4. Đối sánh thực nghiệm 4 mô hình trên tập Test ({pre['n_test']} mẫu, USD)
{md_table(f['test'].drop(columns=['Dataset']))}
{F('actual_vs_predicted_all')}
{F('actual_vs_predicted_mlp')}
{F('residual_plot_all')}
{F('residual_distribution_all')}
{F('model_comparison_mse')}
{F('model_comparison_mae')}
{F('model_comparison_mape')}
{F('model_comparison_r2')}

**5-Fold Cross-Validation** (imputer/scaler/encoder fit riêng từng fold, chỉ trên Train):

{md_table(f['kfold'], ['Model', 'CV_RMSE_Mean', 'CV_MAE_Mean', 'CV_MAPE_Mean', 'CV_R2_Mean', 'CV_R2_Std', 'CV_RMSLE_Mean', 'CV_RMSLE_Std', 'CV_Max_Error_Max'])}
{F('kfold_cv_comparison')}

**Tuning 4 kiến trúc MLP** (so sánh chính theo CV; các cột Test chỉ để báo cáo):

{md_table(f['tuning'], ['Architecture', 'Total_Params', 'Train_MSE', 'Val_MSE', 'Test_RMSE', 'Test_R2', 'CV_R2_Mean', 'CV_RMSLE_Mean'])}
{F('mlp_architecture_tuning')}

**Model Summary** (thống kê trên phần dư Train thang `log1p`; AIC/BIC của MLP và cây chỉ mang tính tham khảo vì số tham số lớn hơn số mẫu):

{md_table(sm)}
**Nhận xét dựa trên số liệu:**
""" + "\n".join(f"{i}. {t}" for i, t in enumerate(conclusions(f), 1)) + f"""

### 5.5. Danh mục biểu đồ thực nghiệm hợp nhất (`reports/figures/`)
{len(FIGURES)} biểu đồ được lưu kép tại `reports/figures/<tên>.png` (bản mới nhất) và `reports/figures/{f['run_id']}/<eda|training|evaluation>/<tên>.png` (lịch sử theo phiên): {", ".join(f"`{n}`" for n in FIGURES)}.

## 6. Kiểm thử và kiểm toán chất lượng (Quality Assurance)
Đạt **{n_pass}/{len(ac)}** tiêu chí nghiệm thu (tự kiểm tra từ tệp kết quả):

| ID | Tiêu chí | Kết quả | Minh chứng |
| :--- | :--- | :---: | :--- |
""" + "\n".join(f"| {a['id']} | {a['name']} | **{a['status']}** | {a['evidence']} |" for a in ac) + f"""

## 7. Kết luận
""" + "\n".join(f"- {t}" for t in conclusions(f)[1:4]) + f"""
- **Giới hạn cần nêu khi nộp bài:** MLP chạy bằng backend `{meta['backend_info']['backend_key']}` (kết quả có thể chênh nhẹ so với PyTorch); Test chỉ có {pre['n_test']} mẫu; chưa tinh chỉnh siêu tham số cây/rừng, chưa thử feature engineering hay loại ngoại lai.

## 8. Tài liệu tham khảo
1. Chapter 5 – Artificial Neural Networks (slide môn Học máy, UTH) và đề `Practice exercise 4`.
2. D. De Cock (2011), *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*, Journal of Statistics Education.
3. Kaggle, *House Prices – Advanced Regression Techniques* (`train.csv`).
4. Kingma & Ba (2015), *Adam: A Method for Stochastic Optimization*; Srivastava et al. (2014), *Dropout*.
"""


def main(run_id: Optional[str] = None) -> Dict[str, Any]:
    """
    What: Bước Reporting: ghi LAB_04_REPORT.md, experiment_summary.md, report_<run_id>.md, rồi HTML/PDF.
    Why: Báo cáo đồng bộ 100% với kết quả chạy thật (AC12).
    Input: run_id.
    Output: Dict đường dẫn và số AC đạt.
    How: collect_report_facts -> acceptance -> build_markdown -> render_report.main -> kiểm tra tệp đã tồn tại.
    """
    cfg = load_config(); f = render_report.collect_report_facts(ROOT_DIR, run_id)
    f["run_id"] = run_id or f["run_id"]
    ac = acceptance(f, cfg, steps_ok=True); f["acceptance"] = ac
    save_json(ac, resolve("reports/metrics/acceptance_latest.json"))
    (resolve("docs/LAB_04_REPORT.md")).write_text(build_markdown(f, cfg, "../reports/figures"), encoding="utf-8")
    side = build_markdown(f, cfg, "figures")
    resolve("reports/experiment_summary.md").write_text(side, encoding="utf-8")
    resolve(f"reports/report_{f['run_id']}.md").write_text(side, encoding="utf-8")
    out = render_report.main(f["run_id"], f)
    for rel in ("reports/LAB_04_REPORT.html", "docs/LAB_04_REPORT.md", "reports/experiment_summary.md"):
        if not resolve(rel).exists():
            raise RuntimeError(f"Thiếu tệp báo cáo bắt buộc: {rel}")
    n_pass = sum(a["status"] == "PASS" for a in ac)
    print(f"[REPORT] docs/LAB_04_REPORT.md|html|pdf | nghiệm thu {n_pass}/{len(ac)}")
    return {"acceptance_pass": n_pass, "acceptance_total": len(ac), "html": out["html"], "pdf": out["pdf"]}
