"""Kết xuất báo cáo HTML tự chứa (ảnh nhúng Base64) và PDF cho LAB04.

Chạy độc lập:  python render_report.py            (đọc kết quả mới nhất trong reports/, models/)
Hoặc được gọi tự động ở bước REPORTING của pipeline (src/report.py).
"""
from __future__ import annotations

import base64
import html
import io
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

FIGS = ["target_distribution", "correlation_heatmap", "feature_distributions", "feature_target_relationships", "train_val_test_split",
        "mlp_training_loss_curve", "mlp_train_vs_val_loss", "training_time_comparison", "actual_vs_predicted_all", "actual_vs_predicted_mlp",
        "residual_plot_all", "residual_distribution_all", "model_comparison_mse", "model_comparison_mae", "model_comparison_mape",
        "model_comparison_r2", "kfold_cv_comparison", "mlp_architecture_tuning"]
MODELS = ["MLP Regression", "Linear Regression", "Decision Tree", "Random Forest"]


def get_project_root() -> Path:
    """What: Thư mục gốc dự án. Why: chạy từ bất kỳ đâu. Input: không. Output: Path. How: thư mục chứa tệp này."""
    return Path(__file__).resolve().parent


def load_b64(path: Path, max_width: int = 1000) -> str:
    """
    What: Đọc ảnh PNG, thu nhỏ về max_width và mã hóa Base64 (data URI).
    Why: HTML tự chứa 100% — mở offline, không phụ thuộc tệp ảnh.
    Input: path, max_width.
    Output: str data URI ('' nếu thiếu ảnh).
    How: Pillow resize LANCZOS -> PNG tối ưu -> base64.
    """
    if not path.exists():
        return ""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.width > max_width:
        im = im.resize((max_width, int(im.height * max_width / im.width)), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _j(path: Path, default=None):
    """
    What: Đọc JSON nếu tệp tồn tại, ngược lại trả mặc định.
    Why: Báo cáo vẫn dựng được khi thiếu một số tệp kết quả.
    Input: path, default.
    Output: Đối tượng Python hoặc default/{}.
    How: json.loads(read_text) có kiểm tra tồn tại.
    """
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else (default if default is not None else {})


def collect_report_facts(root: Path, run_id: Optional[str] = None) -> Dict[str, Any]:
    """
    What: Thu thập toàn bộ số liệu thực nghiệm đã lưu thành một Dict duy nhất.
    Why: Báo cáo MD/HTML/PDF dùng chung một nguồn sự thật (không gõ tay số liệu).
    Input: root, run_id (mặc định lấy từ evaluation_latest.json).
    Output: Dict facts.
    How: Đọc JSON/CSV trong reports/metrics, models/, docs/.
    """
    m = root / "reports" / "metrics"
    ev = _j(m / "evaluation_latest.json")
    rid = run_id or ev.get("run_id")
    meta = _j(root / "models" / "training_metadata.json")
    rd = lambda n, **k: pd.read_csv(m / n, encoding="utf-8-sig", **k) if (m / n).exists() else pd.DataFrame()
    return {"run_id": rid, "eval": ev, "meta": meta, "eda": _j(m / "eda_summary.json"), "pre": meta.get("preprocess", {}),
            "test": rd("test_metrics_comparison.csv"), "all": rd("metrics_summary.csv"), "kfold": rd("kfold_cross_validation.csv"),
            "tuning": rd("mlp_architecture_tuning.csv"), "summary": rd("model_summary.csv"), "outliers": rd("eda_outlier_analysis.csv"),
            "fold_error": rd("kfold_error_analysis.csv"), "history": pd.read_csv(root / "models" / "mlp_training_history.csv", encoding="utf-8-sig"),
            "acceptance": _j(m / "acceptance_latest.json", []), "config": __import__("yaml").safe_load((root / "config.yaml").read_text(encoding="utf-8"))}


def _fmt(v, d=4):
    """
    What: Định dạng một giá trị ô bảng HTML.
    Why: Số lớn không lẻ thập phân, số nhỏ 4 chữ số; chuỗi được escape.
    Input: v, d (số chữ số thập phân).
    Output: str an toàn cho HTML.
    How: Phân nhánh theo kiểu int/float/khác.
    """
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.{d}f}"
    return html.escape(str(v))


def table(df: pd.DataFrame, cols: Optional[List[str]] = None, cls: str = "") -> str:
    """What: DataFrame -> bảng HTML. Why: bảng số liệu trong báo cáo. Input: df, cols, cls. Output: str. How: nối thẻ <table>."""
    if df is None or df.empty:
        return "<p><i>(không có dữ liệu)</i></p>"
    cols = cols or list(df.columns)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{_fmt(r[c])}</td>" for c in cols) + "</tr>" for _, r in df.iterrows())
    return f'<div class="tw"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def img(root: Path, name: str, cap: str = "") -> str:
    """What: Thẻ <img> Base64 kèm chú thích. Why: nhúng biểu đồ. Input: root, name, cap. Output: str HTML. How: load_b64."""
    src = load_b64(root / "reports" / "figures" / f"{name}.png")
    return f'<div class="fig"><img src="{src}" alt="{name}"/><div class="cap">{html.escape(cap or name)}</div></div>' if src else ""


CSS = """
body{font-family:'Segoe UI',Arial,'DejaVu Sans',sans-serif;color:#1f2937;margin:0;background:#f3f4f6;line-height:1.55;font-size:14px}
.wrap{max-width:1080px;margin:0 auto;background:#fff;padding:0 34px 40px}
.hero{background:#0b3d91;color:#fff;margin:0 -34px 18px;padding:26px 34px}
.hero h1{margin:0 0 6px;font-size:25px}.hero p{margin:3px 0;opacity:.92}
.flow{margin:14px 0 6px;text-align:center}
.node{display:inline-block;background:#eef2ff;border:2px solid #1f4fd8;border-radius:8px;padding:8px 12px;font-weight:600;font-size:12.5px;margin:3px}
.arrow{display:inline-block;color:#1f4fd8;font-weight:700;margin:0 1px}
h2{color:#0b3d91;border-bottom:3px solid #1f4fd8;padding-bottom:5px;margin-top:34px;font-size:20px}
h3{color:#1f2937;margin:20px 0 6px;font-size:15.5px}
.tw{overflow-x:auto;margin:8px 0 14px}
table{border-collapse:collapse;width:100%;font-size:12px}
th{background:#0b3d91;color:#fff;padding:6px 8px;text-align:right;border:1px solid #0b3d91}
th:first-child,td:first-child{text-align:left}
td{padding:5px 8px;border:1px solid #d1d5db;text-align:right}
tr:nth-child(even) td{background:#f9fafb}
.fig{text-align:center;margin:12px 0;page-break-inside:avoid}.fig img{max-width:100%;border:1px solid #e5e7eb}
.cap{font-size:12px;color:#6b7280;margin-top:3px}
.box{background:#eff6ff;border-left:5px solid #1f4fd8;padding:9px 14px;margin:10px 0}
.warn{background:#fffbeb;border-left:5px solid #d97706;padding:9px 14px;margin:10px 0}
.ok{background:#ecfdf5;border-left:5px solid #059669;padding:9px 14px;margin:10px 0}
.pass{color:#059669;font-weight:700}.fail{color:#dc2626;font-weight:700}
code{background:#f3f4f6;padding:1px 5px;border-radius:3px;font-size:12px}
.eq{background:#f9fafb;border:1px solid #e5e7eb;padding:8px 12px;margin:8px 0;font-family:'DejaVu Sans Mono',Consolas,monospace;font-size:12.5px}
button{background:#1f4fd8;color:#fff;border:0;padding:7px 14px;border-radius:5px;cursor:pointer;margin:6px 0}
@media print{button{display:none}body{background:#fff}.wrap{padding:0 6px}}
"""


def render_html(f: Dict[str, Any], root: Path) -> str:
    """
    What: Dựng toàn bộ trang HTML báo cáo (Flow Map + 8 giai đoạn) từ facts.
    Why: Báo cáo tương tác tự chứa theo bố cục của dự án mẫu.
    Input: f (collect_report_facts), root.
    Output: str HTML.
    How: Ghép các khối <section> với bảng/biểu đồ từ dữ liệu thực.
    """
    cfg, meta, eda, pre, tr = f["config"], f["meta"], f["eda"], f["pre"], f["meta"].get("training", {})
    arch = meta.get("mlp_architecture", {}); layers = arch.get("layers", [])
    chain = " → ".join(str(l["units"]) for l in layers)
    test, kf, tu, hist = f["test"], f["kfold"], f["tuning"], f["history"]
    t_idx = test.set_index("Model")
    best_r2 = test.loc[test.R2.idxmax(), "Model"]; best_rmsle = test.loc[test.RMSLE.idxmin(), "Model"]
    top_corr = list(eda.get("correlation_with_target", {}).items())
    top_corr = sorted(top_corr, key=lambda kv: -abs(kv[1]))[:6]
    out_df = f["outliers"].sort_values("IQR_Outlier_Pct", ascending=False).head(8)[["Feature", "Q1", "Q3", "IQR", "Lower_Bound", "Upper_Bound", "IQR_Outlier_Count", "IQR_Outlier_Pct", "ZScore_gt3_Count"]] if not f["outliers"].empty else f["outliers"]
    summ = f["summary"]; ms_cols = ["Model", "No_Parameters", "Log_Likelihood", "AIC", "BIC", "F_Statistic", "Train_R2", "Adj_R2", "Test_R2", "Durbin_Watson", "Jarque_Bera_JB", "Residual_Skew", "Residual_Kurtosis"]
    ac = f["acceptance"]; n_pass = sum(a["status"] == "PASS" for a in ac)
    layer_rows = pd.DataFrame([{"Layer": l["name"], "Units": l["units"], "Activation": l["activation"]} for l in layers])
    flow = ["DATA LOADING", "EDA", "PREPROCESSING", "TRAINING", "EVALUATION + MODEL SUMMARY", "REPORTING"]
    flow_html = '<span class="arrow">&rarr;</span>'.join(f'<span class="node">{i}. {n}</span>' for i, n in enumerate(flow, 1))
    ac_rows = "".join(f'<tr><td>{a["id"]}</td><td style="text-align:left">{html.escape(a["name"])}</td><td class="{"pass" if a["status"] == "PASS" else "fail"}">{a["status"]}</td><td style="text-align:left">{html.escape(a["evidence"])}</td></tr>' for a in ac)
    inst = [m for m in kf.itertuples() if m.CV_R2_Std > 0.1] if not kf.empty else []
    inst_txt = ("; ".join(f"{m.Model} (CV R² = {m.CV_R2_Mean:.3f} ± {m.CV_R2_Std:.3f})" for m in inst))
    fe = f["fold_error"]
    worst = ""
    if not fe.empty:
        w = fe.sort_values("Max_Error", ascending=False).iloc[0]
        worst = (f"Sai số lớn nhất khi kiểm định chéo: <b>{w.Model}</b>, fold {int(w.Fold)}, dòng dữ liệu <code>{int(w.Worst_Row_Index)}</code> (Id {int(w.Worst_Row_Index) + 1}) "
                 f"(GrLivArea = {w.Worst_GrLivArea:,.0f} ft², giá thật ${w.Worst_Actual:,.0f}, dự đoán ${w.Worst_Pred:,.0f}).")
    gl = eda.get("grlivarea_gt_4000", [])
    return f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>LAB04 — MLP Regression: Ames House Prices</title><style>{CSS}</style></head><body><div class="wrap">
<div class="hero"><h1>Dự Đoán Giá Nhà với Mạng Nơ-ron Đa Tầng (MLP Regression)</h1>
<p>Học phần Học máy — Chương 5: Artificial Neural Networks — Practice Exercise 4 &nbsp;|&nbsp; Bộ dữ liệu: Ames Housing (Kaggle House Prices)</p>
<p>Run ID: <b>{f['run_id']}</b> &nbsp;|&nbsp; Backend MLP: {html.escape(meta.get('backend_info', {}).get('mlp_backend', ''))} &nbsp;|&nbsp; Seed {cfg['data']['random_state']}</p></div>
<button type="button" onclick="window.print()">In / Lưu PDF</button>

<h2>1. Kiến trúc Phân tách Chống Rò rỉ Dữ liệu &amp; Đối sánh Đa Mô hình</h2>
<div class="flow">{flow_html}</div>
<div class="box">Dữ liệu {pre.get('n_total')} mẫu được chia <b>Train {pre.get('n_train')} / Test {pre.get('n_test')}</b> <u>trước</u> mọi bước học tham số; imputer, scaler, one-hot encoder chỉ <code>fit</code> trên Train;
Validation {pre.get('n_val')} mẫu tách từ Train để EarlyStopping; Test chỉ mở một lần ở bước đánh giá. Bốn mô hình được đối sánh trên cùng tập Test: MLP Regression, Linear Regression, Decision Tree, Random Forest.</div>

<h2>2. Lan truyền Thuận, Lan truyền Ngược &amp; Hệ thống 5 Chỉ số Đánh giá Hồi quy</h2>
<h3>2.1. Lan truyền thuận (Forward Propagation)</h3>
<div class="eq">z⁽ˡ⁾ = a⁽ˡ⁻¹⁾W⁽ˡ⁾ + b⁽ˡ⁾ ;  a⁽ˡ⁾ = ReLU(z⁽ˡ⁾) (tầng ẩn) ;  ŷ = a⁽ᴸ⁻¹⁾W⁽ᴸ⁾ + b⁽ᴸ⁾ (tầng ra tuyến tính)</div>
<h3>2.2. Lan truyền ngược (Backpropagation) &amp; Adam + điều chuẩn L2</h3>
<div class="eq">𝓛 = (1/N)·Σ(yᵢ − ŷᵢ)² + λ·Σ‖W⁽ˡ⁾‖² ;  λ = {cfg['mlp_model']['l2_lambda']} ;  ∂𝓛/∂z_out = 2(ŷ − y)/N</div>
<p>Adam (η = {cfg['mlp_model']['learning_rate']}, β₁ = {cfg['mlp_model']['beta_1']}, β₂ = {cfg['mlp_model']['beta_2']}); Dropout p = {cfg['mlp_model']['dropout_rate']}; mini-batch {cfg['mlp_model']['batch_size']}; mục tiêu huấn luyện là log1p(SalePrice).</p>
<h3>2.3. Hệ thống chỉ số đánh giá</h3>
<div class="eq">MSE = (1/N)Σ(y−ŷ)² ; RMSE = √MSE ; MAE = (1/N)Σ|y−ŷ| ; MAPE = (100/N)Σ|(y−ŷ)/y| ; R² = 1 − SSᵣₑₛ/SSₜₒₜ ; RMSLE = √[(1/N)Σ(ln(1+y) − ln(1+ŷ))²]</div>

<h2>3. Nạp Trực Tiếp Ames Housing CSV &amp; Phân Tích Cấu Trúc Tương Quan</h2>
<div class="box"><b>{eda.get('n_samples')} mẫu × {eda.get('n_samples') and eda.get('n_features')+2} cột</b> ({eda.get('n_numeric_features')} đặc trưng số, {eda.get('n_categorical_features')} đặc trưng phân loại), {eda.get('total_missing_values'):,} ô thiếu ở {eda.get('columns_with_missing')} cột, {eda.get('duplicate_records')} dòng trùng lặp.
Độ lệch SalePrice = <b>{eda.get('target_skew', 0):.3f}</b> → sau log1p = <b>{eda.get('target_log_skew', 0):.3f}</b>. Tương quan mạnh nhất: {", ".join(f"{k} (r = {v:+.3f})" for k, v in top_corr)}.</div>
<div class="warn">Ở Ames, <code>NA</code> trong cột phân loại nghĩa là "không có" (không hồ bơi, hàng rào, hầm...), nên được mã hóa thành mức <code>"None"</code>, không coi là thiếu dữ liệu ngẫu nhiên.</div>
{img(root, 'target_distribution', 'Hình 1: Phân phối SalePrice và log1p(SalePrice)')}{img(root, 'correlation_heatmap', 'Hình 2: Ma trận tương quan Pearson')}
{img(root, 'feature_distributions', 'Hình 3: Phân phối các đặc trưng quan trọng')}{img(root, 'feature_target_relationships', 'Hình 4: Quan hệ đặc trưng – giá nhà')}
<h3>Bảng 3.1: Kiểm toán Ngoại lai (IQR &amp; Z-Score &gt; 3 — giữ nguyên dữ liệu gốc, 8 cột nhiều ngoại lai nhất)</h3>{table(out_df)}
<div class="warn">{len(gl)} dòng có GrLivArea &gt; 4000 ft²: {", ".join(f"({g['GrLivArea']:,.0f} ft², ${g['SalePrice']:,.0f})" for g in gl)}. Các dòng này được giữ nguyên (không xóa) theo quy tắc kiểm toán.</div>

<h2>4. Phân Tách Train / Val / Test &amp; Chuẩn Hóa Độc Lập</h2>
<div class="ok">Train {pre.get('n_train')} (Train_sub {pre.get('n_train_sub')} + Validation {pre.get('n_val')}) / Test {pre.get('n_test')} · <code>scaler_samples_seen = {pre.get('scaler_samples_seen')}</code> · <code>leakage_free_verified = {pre.get('leakage_free_verified')}</code> · {pre.get('n_raw_features')} đặc trưng thô → <b>{pre.get('n_features_after_encoding')}</b> sau One-Hot · cột số bị loại do thiếu &gt; {int(cfg['data']['missing_drop_threshold']*100)}%: {len(pre.get('dropped_columns', []))}.</div>
{img(root, 'train_val_test_split', 'Hình 5: Số mẫu và phân phối SalePrice theo từng tập')}

<h2>5. Kiến Trúc Sequential MLP Regressor ({arch.get('n_parameters', 0):,} Tham Số) &amp; 3 Mô Hình Đối Chứng</h2>
<p>Kiến trúc: <b>{chain}</b> (ReLU ở tầng ẩn, Dropout {arch.get('dropout_rate')}, tầng ra Linear). Tối ưu hóa Adam, L2 = {arch.get('l2_lambda')}, batch {arch.get('batch_size')}.</p>{table(layer_rows)}
<p>Mô hình đối chứng: Linear Regression (OLS), Decision Tree (max_depth = {cfg['baseline_models']['decision_tree']['max_depth']}), Random Forest (n_estimators = {cfg['baseline_models']['random_forest']['n_estimators']}, max_depth = {cfg['baseline_models']['random_forest']['max_depth']}, max_features = "sqrt").</p>

<h2>6. Hội Tụ Hàm Mất Mát MSE &amp; Khôi Phục Trọng Số Tối Ưu (Epoch {tr.get('best_epoch')})</h2>
<div class="box">Huấn luyện {tr.get('epochs_run')}/{tr.get('epochs_configured')} epoch, tốt nhất tại epoch <b>{tr.get('best_epoch')}</b> (val MSE thang log = {tr.get('best_val_mse_log', 0):.5f}); thời gian: {", ".join(f"{k}: {v}s" for k, v in meta.get('training_time_seconds', {}).items())}.</div>
{img(root, 'mlp_training_loss_curve', 'Hình 6: Đường cong MSE và MAE')}{img(root, 'mlp_train_vs_val_loss', 'Hình 7: Train vs Validation loss')}{img(root, 'training_time_comparison', 'Hình 8: Thời gian huấn luyện')}

<h2>7. Bảng So Sánh 4 Mô Hình Trên 5 Chỉ Số &amp; Phân Tích Phần Dư</h2>
<h3>Bảng 7.1: Đối sánh 4 mô hình trên tập Test ({pre.get('n_test')} mẫu, đơn vị USD)</h3>{table(test.drop(columns=['Dataset']))}
<div class="box">RMSLE thấp nhất: <b>{best_rmsle}</b> ({t_idx.RMSLE[best_rmsle]:.4f}); R² cao nhất: <b>{best_r2}</b> ({t_idx.R2[best_r2]:.4f}). MLP: RMSLE {t_idx.RMSLE['MLP Regression']:.4f}, R² {t_idx.R2['MLP Regression']:.4f}.</div>
{img(root, 'actual_vs_predicted_all', 'Hình 9: Actual vs Predicted')}{img(root, 'actual_vs_predicted_mlp', 'Hình 10: Actual vs Predicted — MLP')}{img(root, 'residual_plot_all', 'Hình 11: Phần dư theo giá dự đoán')}{img(root, 'residual_distribution_all', 'Hình 12: Phân phối phần dư')}
{img(root, 'model_comparison_mse', 'Hình 13: So sánh MSE')}{img(root, 'model_comparison_mae', 'Hình 14: So sánh MAE')}{img(root, 'model_comparison_mape', 'Hình 15: So sánh MAPE')}{img(root, 'model_comparison_r2', 'Hình 16: So sánh R²')}
<h3>Bảng 7.2: 5-Fold Cross-Validation (imputer/scaler/encoder fit riêng từng fold; chỉ trên Train)</h3>{table(kf, ['Model', 'CV_MSE_Mean', 'CV_RMSE_Mean', 'CV_MAE_Mean', 'CV_MAPE_Mean', 'CV_R2_Mean', 'CV_R2_Std', 'CV_RMSLE_Mean', 'CV_RMSLE_Std', 'CV_Max_Error_Max'])}
<div class="warn">{('Mô hình có độ lệch chuẩn R² giữa các fold &gt; 0,1: ' + inst_txt + '. ') if inst_txt else ''}R² thang USD rất nhạy với vài dòng ngoại lai; RMSLE (sai số tương đối) ổn định hơn. {worst}</div>
{img(root, 'kfold_cv_comparison', 'Hình 17: 5-Fold CV')}
<h3>Bảng 7.3: Đối sánh Tuning Kiến trúc Mạng MLP (so sánh chính theo CV; cột Test chỉ để báo cáo)</h3>{table(tu)}{img(root, 'mlp_architecture_tuning', 'Hình 18: Tuning kiến trúc MLP')}
<h3>Bảng 7.4: Chẩn đoán Thống kê Phần dư &amp; Thông tin Mô hình (Model Summary, thang log1p)</h3>{table(summ, [c for c in ms_cols if c in summ.columns])}
<p style="font-size:12px;color:#6b7280">AIC/BIC của MLP và cây chỉ mang tính tham khảo vì số tham số lớn hơn số mẫu Train; chi tiết ở <code>docs/Model_Summary.md</code>.</p>

<h2>8. Ma Trận Kiểm Định Hệ Thống &amp; Bảng Tiêu Chí Chấp Nhận ({n_pass}/{len(ac)} PASS)</h2>
<div class="tw"><table><thead><tr><th>ID</th><th>Tiêu chí</th><th>Kết quả</th><th>Minh chứng</th></tr></thead><tbody>{ac_rows}</tbody></table></div>
<p style="font-size:12px;color:#6b7280;margin-top:24px">Báo cáo được sinh tự động từ kết quả chạy thật (Run {f['run_id']}); không có số liệu nhập tay.</p>
</div></body></html>"""


def _find_wkhtmltopdf() -> Optional[str]:
    """
    What: Tìm tệp thực thi wkhtmltopdf.
    Why: Xuất PDF khi có công cụ; thiếu thì bỏ qua êm.
    Input: Không.
    Output: Đường dẫn hoặc None.
    How: shutil.which.
    """
    return shutil.which("wkhtmltopdf")


def export_html_to_pdf(html_path: Path, pdf_path: Path) -> bool:
    """
    What: Chuyển HTML sang PDF bằng wkhtmltopdf.
    Why: Xuất bản PDF để nộp bài.
    Input: html_path, pdf_path.
    Output: bool thành công.
    How: subprocess wkhtmltopdf (A4, cho phép đọc tệp cục bộ); False nếu thiếu công cụ.
    """
    exe = _find_wkhtmltopdf()
    if not exe:
        print("[RENDER] Không tìm thấy wkhtmltopdf — bỏ qua PDF (mở HTML rồi chọn 'In / Lưu PDF').")
        return False
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([exe, "--quiet", "--enable-local-file-access", "--page-size", "A4", "--margin-top", "12mm", "--margin-bottom", "12mm",
                        "--margin-left", "10mm", "--margin-right", "10mm", str(html_path), str(pdf_path)], capture_output=True, text=True, timeout=240)
    return pdf_path.exists() and pdf_path.stat().st_size > 10_000


def main(run_id: Optional[str] = None, facts: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """
    What: Dựng HTML + PDF và sao chép tới các vị trí chuẩn.
    Why: Sinh reports/LAB_04_REPORT.html|pdf, docs/LAB_04_REPORT.html|pdf và reports/report_<run_id>.html|pdf.
    Input: run_id, facts (tùy chọn).
    Output: Dict đường dẫn.
    How: collect_report_facts -> render_html -> ghi tệp -> export_html_to_pdf -> copy.
    """
    root = get_project_root(); f = facts or collect_report_facts(root, run_id); rid = f["run_id"]
    target = root / "reports" / "LAB_04_REPORT.html"
    target.write_text(render_html(f, root), encoding="utf-8")
    for extra in (root / "docs" / "LAB_04_REPORT.html", root / "reports" / f"report_{rid}.html"):
        shutil.copy2(target, extra)
    pdf = root / "reports" / "LAB_04_REPORT.pdf"; ok = export_html_to_pdf(target, pdf)
    if ok:
        for extra in (root / "docs" / "LAB_04_REPORT.pdf", root / "reports" / f"report_{rid}.pdf"):
            shutil.copy2(pdf, extra)
    print(f"[RENDER] HTML {target.stat().st_size:,} bytes" + (f" | PDF {pdf.stat().st_size:,} bytes" if ok else " | PDF: bỏ qua"))
    return {"html": str(target), "pdf": str(pdf) if ok else ""}


if __name__ == "__main__":
    main()
