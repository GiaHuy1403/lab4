"""Trực quan hóa (`src/visualize.py`): 18 biểu đồ lưu kép (Dual-Storage):
reports/figures/<tên>.png (bản mới nhất) và reports/figures/<run_id>/<eda|training|evaluation>/<tên>.png (lịch sử theo phiên)."""
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

from src.utils import ensure_dir, load_config, resolve

sns.set_theme(style="whitegrid")
COLORS = {"MLP Regression": "#1f4fd8", "Linear Regression": "#d97706", "Decision Tree": "#059669", "Random Forest": "#9333ea"}
USD = FuncFormatter(lambda x, _: (f"-${abs(x) / 1000:,.0f}k" if x < 0 else f"${x / 1000:,.0f}k"))
MODELS = ["MLP Regression", "Linear Regression", "Decision Tree", "Random Forest"]


def create_stage_figure_dir(run_id: str, stage: str) -> Path:
    """
    What: Tạo thư mục lịch sử reports/figures/<run_id>/<stage>/.
    Why: Lưu biểu đồ theo từng phiên thực nghiệm.
    Input: run_id, stage (eda|training|evaluation).
    Output: Path thư mục.
    How: ensure_dir.
    """
    return ensure_dir(resolve(f"reports/figures/{run_id}/{stage}"))


def _save(fig, name: str, run_id: str, stage: str, dpi: int) -> List[str]:
    """
    What: Lưu một Figure vào cả 2 nơi (Single Source of Truth + thư mục theo run).
    Why: AC10 — hợp nhất biểu đồ tại reports/figures/ kèm lịch sử theo run_id.
    Input: fig, name (không đuôi), run_id, stage, dpi.
    Output: List đường dẫn tương đối đã lưu.
    How: fig.savefig hai lần rồi đóng figure.
    """
    fig.tight_layout()
    a = resolve(f"reports/figures/{name}.png"); b = create_stage_figure_dir(run_id, stage) / f"{name}.png"
    ensure_dir(a.parent)
    fig.savefig(a, dpi=dpi, bbox_inches="tight"); fig.savefig(b, dpi=dpi, bbox_inches="tight"); plt.close(fig)
    return [f"reports/figures/{name}.png", f"reports/figures/{run_id}/{stage}/{name}.png"]


def plot_eda_figures(run_id: str, df: pd.DataFrame, cfg: Dict[str, Any]) -> List[str]:
    """
    What: Vẽ 4 biểu đồ EDA: phân phối giá, heatmap tương quan, phân phối đặc trưng, quan hệ đặc trưng–giá.
    Why: Hiểu độ lệch của SalePrice và các đặc trưng quan trọng trước khi mô hình hóa.
    Input: run_id, df (dữ liệu gốc), cfg.
    Output: List đường dẫn biểu đồ.
    How: seaborn/matplotlib; chọn đặc trưng theo |Pearson r| với SalePrice.
    """
    dpi, t = cfg["logging"]["figure_dpi"], cfg["data"]["target_column"]
    num = df.drop(columns=[cfg["data"]["id_column"]]).select_dtypes("number")
    corr = num.corr()[t].drop(t); top = corr.abs().sort_values(ascending=False).index.tolist()
    out: List[str] = []

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    sns.histplot(df[t], kde=True, ax=ax[0], color="#1f4fd8")
    ax[0].axvline(df[t].mean(), color="red", ls="--", label=f"Mean=${df[t].mean():,.0f}"); ax[0].axvline(df[t].median(), color="green", ls="--", label=f"Median=${df[t].median():,.0f}")
    ax[0].set_title(f"Phân phối {t} (skew = {df[t].skew():.2f})", fontweight="bold"); ax[0].xaxis.set_major_formatter(USD); ax[0].legend()
    sns.histplot(np.log1p(df[t]), kde=True, ax=ax[1], color="#059669"); ax[1].set_title(f"Phân phối log1p({t}) (skew = {np.log1p(df[t]).skew():.2f})", fontweight="bold")
    sns.boxplot(x=df[t], ax=ax[2], color="#d97706"); ax[2].xaxis.set_major_formatter(USD); ax[2].set_title(f"Boxplot {t} (ngoại lai IQR)", fontweight="bold")
    out += _save(fig, "target_distribution", run_id, "eda", dpi)

    cols = [t] + top[:14]
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    c = num[cols].corr(); sns.heatmap(c, mask=np.triu(np.ones_like(c, bool), 1), annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7.5}, ax=ax)
    ax.set_title(f"Ma trận tương quan Pearson — top 14 đặc trưng số và {t}", fontweight="bold")
    out += _save(fig, "correlation_heatmap", run_id, "eda", dpi)

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for a, c_ in zip(ax.ravel(), top[:6]):
        sns.histplot(num[c_], kde=True, ax=a, color="#1f4fd8"); a.set_title(f"{c_} (skew = {num[c_].skew():.2f})", fontweight="bold")
    out += _save(fig, "feature_distributions", run_id, "eda", dpi)

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for a, c_ in zip(ax.ravel(), top[:6]):
        sns.regplot(x=num[c_], y=num[t], ax=a, scatter_kws={"s": 8, "alpha": .35, "color": "#1f4fd8"}, line_kws={"color": "red"})
        a.yaxis.set_major_formatter(USD); a.set_title(f"{c_} vs {t} (r = {corr[c_]:+.3f})", fontweight="bold")
    out += _save(fig, "feature_target_relationships", run_id, "eda", dpi)
    return out


def plot_training_figures(run_id: str, s: Dict[str, Any], hist: pd.DataFrame, times: Dict[str, float], best_epoch: int, cfg: Dict[str, Any]) -> List[str]:
    """
    What: Vẽ 4 biểu đồ huấn luyện: chia tập, đường cong loss/MAE, Train vs Validation, thời gian huấn luyện.
    Why: Chứng minh chống rò rỉ, hội tụ và EarlyStopping.
    Input: run_id, s (prepare_splits), hist (lịch sử MLP), times (giây), best_epoch, cfg.
    Output: List đường dẫn biểu đồ.
    How: matplotlib/seaborn.
    """
    dpi = cfg["logging"]["figure_dpi"]; out: List[str] = []; i = s["info"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    labels, vals, cols = ["Train (MLP Fit)", "Validation (Monitor)", "Test (Hold-out)"], [i["n_train_sub"], i["n_val"], i["n_test"]], ["#1f4fd8", "#d97706", "#059669"]
    b = ax[0].bar(labels, vals, color=cols, width=.55)
    for r, v in zip(b, vals):
        ax[0].text(r.get_x() + r.get_width() / 2, v + max(vals) * .01, f"{v} mẫu\n({v / i['n_total'] * 100:.1f}%)", ha="center", fontsize=10)
    ax[0].set_ylim(0, max(vals) * 1.22); ax[0].set_ylabel("Số lượng mẫu"); ax[0].set_title("Số lượng mẫu theo Phân vùng Dữ liệu (Chống Data Leakage)", fontweight="bold")
    for nm, y, c in zip(labels, [s["y_train_sub_usd"], s["y_val_usd"], s["y_test_usd"]], cols):
        sns.kdeplot(y, ax=ax[1], color=c, lw=2, label=f"{nm.split(' (')[0]} (mean=${y.mean() / 1000:,.0f}k)")
    ax[1].xaxis.set_major_formatter(USD); ax[1].set_xlabel("SalePrice (USD)"); ax[1].legend(); ax[1].set_title("Đối chiếu Phân phối SalePrice giữa Train, Validation và Test", fontweight="bold")
    out += _save(fig, "train_val_test_split", run_id, "training", dpi)

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    ax[0].plot(hist.epoch, hist.loss, color="#1f4fd8", label="Train loss (MSE)"); ax[0].plot(hist.epoch, hist.val_loss, color="#d97706", label="Validation loss (MSE)")
    ax[0].axvline(best_epoch, color="green", ls="--", label=f"Best epoch = {best_epoch}"); ax[0].set_yscale("log"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("MSE (thang log1p)")
    ax[0].legend(); ax[0].set_title("Đường cong hàm mất mát MSE", fontweight="bold")
    ax[1].plot(hist.epoch, hist.mae, color="#1f4fd8", label="Train MAE"); ax[1].plot(hist.epoch, hist.val_mae, color="#d97706", label="Validation MAE")
    ax[1].axvline(best_epoch, color="green", ls="--"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("MAE (thang log1p)"); ax[1].legend(); ax[1].set_title("Đường cong MAE", fontweight="bold")
    out += _save(fig, "mlp_training_loss_curve", run_id, "training", dpi)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hist.epoch, hist.loss, color="#1f4fd8", lw=2, label="Train"); ax.plot(hist.epoch, hist.val_loss, color="#d97706", lw=2, label="Validation")
    ax.fill_between(hist.epoch, hist.loss, hist.val_loss, color="#d97706", alpha=.12, label="Khoảng cách Train–Val (overfitting gap)")
    ax.axvline(best_epoch, color="green", ls="--", label=f"Khôi phục trọng số epoch {best_epoch}"); ax.set_yscale("log")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE (thang log1p)"); ax.legend(); ax.set_title("MLP: Train vs Validation loss", fontweight="bold")
    out += _save(fig, "mlp_train_vs_val_loss", run_id, "training", dpi)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = list(times); v = [times[n] for n in names]
    bars = ax.barh(names, v, color=[COLORS[n] for n in names]); ax.set_xscale("log"); ax.set_xlabel("Thời gian huấn luyện (giây, thang log)")
    for r, x in zip(bars, v):
        ax.text(x * 1.1, r.get_y() + r.get_height() / 2, f"{x:.3f}s", va="center")
    ax.set_title("So sánh Thời gian Huấn luyện các Mô hình", fontweight="bold")
    out += _save(fig, "training_time_comparison", run_id, "training", dpi)
    return out


def plot_evaluation_figures(run_id: str, s: Dict[str, Any], test_df: pd.DataFrame, preds: Dict[str, np.ndarray], ms_out: Dict[str, Any],
                            meta: Dict[str, Any], cfg: Dict[str, Any]) -> List[str]:
    """
    What: Vẽ 10 biểu đồ đánh giá: Actual vs Predicted, phần dư, so sánh MSE/MAE/MAPE/R², K-Fold CV, tuning kiến trúc.
    Why: Trực quan hóa sai lệch dự đoán và so sánh công bằng 4 mô hình (Task 5–6 của đề bài).
    Input: run_id, s, test_df (bảng chỉ số Test), preds (USD theo mô hình), ms_out (kfold/tuning), meta, cfg.
    Output: List đường dẫn biểu đồ.
    How: matplotlib/seaborn.
    """
    dpi = cfg["logging"]["figure_dpi"]; out: List[str] = []; y = s["y_test_usd"]; lim = [y.min() * .9, y.max() * 1.05]
    t = test_df.set_index("Model")

    fig, ax = plt.subplots(1, 4, figsize=(20, 4.8), sharex=True, sharey=True)
    for a, n in zip(ax, MODELS):
        a.scatter(y, preds[n], s=14, alpha=.6, color=COLORS[n]); a.plot(lim, lim, "r--", lw=1.2)
        a.set_title(f"{n}\nR²={t.R2[n]:.4f} | RMSE=${t.RMSE[n]:,.0f}", fontweight="bold"); a.set_xlabel("Giá thực tế (USD)"); a.xaxis.set_major_formatter(USD); a.yaxis.set_major_formatter(USD)
    ax[0].set_ylabel("Giá dự đoán (USD)")
    out += _save(fig, "actual_vs_predicted_all", run_id, "evaluation", dpi)

    fig, ax = plt.subplots(figsize=(7.5, 6.5)); n = "MLP Regression"; err = np.abs(y - preds[n]) / y * 100
    sc = ax.scatter(y, preds[n], c=err, cmap="viridis_r", s=22, alpha=.8); plt.colorbar(sc, label="Sai số tuyệt đối (%)")
    ax.plot(lim, lim, "r--", label="Dự đoán hoàn hảo (y = x)"); ax.xaxis.set_major_formatter(USD); ax.yaxis.set_major_formatter(USD)
    ax.set_xlabel("Giá thực tế (USD)"); ax.set_ylabel("Giá dự đoán (USD)"); ax.legend(loc="upper left")
    ax.set_title(f"Actual vs Predicted — MLP Regression\nR²={t.R2[n]:.4f} | RMSE=\\${t.RMSE[n]:,.0f} | MAE=\\${t.MAE[n]:,.0f} | MAPE={t.MAPE[n]:.2f}%", fontweight="bold")
    out += _save(fig, "actual_vs_predicted_mlp", run_id, "evaluation", dpi)

    fig, ax = plt.subplots(1, 4, figsize=(20, 4.6), sharey=True)
    for a, n in zip(ax, MODELS):
        a.scatter(preds[n], y - preds[n], s=14, alpha=.6, color=COLORS[n]); a.axhline(0, color="red", ls="--"); a.xaxis.set_major_formatter(USD); a.yaxis.set_major_formatter(USD)
        a.set_title(n, fontweight="bold"); a.set_xlabel("Giá dự đoán (USD)")
    ax[0].set_ylabel("Phần dư = thực tế − dự đoán (USD)")
    out += _save(fig, "residual_plot_all", run_id, "evaluation", dpi)

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for a, n in zip(ax.ravel(), MODELS):
        e = y - preds[n]; sns.histplot(e, kde=True, ax=a, color=COLORS[n]); a.axvline(0, color="red", ls="--"); a.xaxis.set_major_formatter(USD)
        a.set_title(f"{n} — mean=\\${e.mean():,.0f}, std=\\${e.std():,.0f}", fontweight="bold"); a.set_xlabel("Phần dư (USD)")
    out += _save(fig, "residual_distribution_all", run_id, "evaluation", dpi)

    for key, label, fmt, better in (("MSE", "MSE (USD²)", "{:,.3g}", "thấp hơn = tốt hơn"), ("MAE", "MAE (USD)", "${:,.0f}", "thấp hơn = tốt hơn"),
                                   ("MAPE", "MAPE (%)", "{:.2f}%", "thấp hơn = tốt hơn"), ("R2", "R² Score", "{:.4f}", "cao hơn = tốt hơn")):
        fig, ax = plt.subplots(figsize=(8.5, 4.8)); v = [t[key][n] for n in MODELS]
        bars = ax.bar([n.replace(" ", "\n") for n in MODELS], v, color=[COLORS[n] for n in MODELS], width=.6)
        for r, x in zip(bars, v):
            ax.text(r.get_x() + r.get_width() / 2, x, fmt.format(x), ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_ylabel(label); ax.set_title(f"So sánh {label} trên tập Test ({better})", fontweight="bold")
        if key == "R2":
            ax.set_ylim(min(v) * .9, 1.0)
        out += _save(fig, f"model_comparison_{key.lower()}", run_id, "evaluation", dpi)

    kf = ms_out["kfold"]; fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    ax[0].bar([n.replace(" ", "\n") for n in kf.Model], kf.CV_R2_Mean, yerr=kf.CV_R2_Std, capsize=6, color=[COLORS[n] for n in kf.Model])
    for k, r in enumerate(kf.itertuples()):
        top = r.CV_R2_Mean + r.CV_R2_Std; clipped = top > 0.97       # thanh sai số vượt trục -> đặt nhãn trong khung
        ax[0].text(k, min(top + .005, 0.93), f"{r.CV_R2_Mean:.4f}" + (f"\n(±{r.CV_R2_Std:.2f}, thanh bị cắt)" if clipped else ""), ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax[0].set_ylim(min(kf.CV_R2_Mean) * .85, 1.0); ax[0].set_ylabel("CV R² (mean ± std)"); ax[0].set_title("5-Fold CV: R² (cao hơn = tốt hơn)", fontweight="bold")
    ax[1].bar([n.replace(" ", "\n") for n in kf.Model], kf.CV_RMSE_Mean, color=[COLORS[n] for n in kf.Model])
    for k, r in enumerate(kf.itertuples()):
        ax[1].text(k, r.CV_RMSE_Mean, f"${r.CV_RMSE_Mean:,.0f}", ha="center", va="bottom", fontweight="bold")
    ax[1].set_ylabel("CV RMSE (USD)"); ax[1].set_title("5-Fold CV: RMSE (thấp hơn = tốt hơn)", fontweight="bold")
    out += _save(fig, "kfold_cv_comparison", run_id, "evaluation", dpi)

    tu = ms_out["tuning"]; short = [a.split(" (")[0].replace("MLP_", "") + "\n" + h for a, h in zip(tu.Architecture, tu.Hidden_Units)]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8)); x = np.arange(len(tu)); w = .38
    ax[0].bar(x - w / 2, tu.Test_R2, w, label="Test R²", color="#1f4fd8"); ax[0].bar(x + w / 2, tu.CV_R2_Mean, w, label="CV R² (Train)", color="#059669")
    ax[0].set_xticks(x); ax[0].set_xticklabels(short); ax[0].set_ylim(min(tu.CV_R2_Mean.min(), tu.Test_R2.min()) * .9, 1.0); ax[0].legend(); ax[0].set_title("Tuning kiến trúc MLP: R²", fontweight="bold")
    sc = ax[1].scatter(tu.Total_Params, tu.Test_RMSE, s=140, c=tu.CV_R2_Mean, cmap="viridis"); plt.colorbar(sc, ax=ax[1], label="CV R²")
    for r in tu.itertuples():
        ax[1].annotate(r.Architecture.split(" (")[0].replace("MLP_", ""), (r.Total_Params, r.Test_RMSE), xytext=(6, 6), textcoords="offset points")
    ax[1].set_xscale("log"); ax[1].set_xlabel("Số tham số (thang log)"); ax[1].set_ylabel("Test RMSE (USD)"); ax[1].set_title("Độ phức tạp so với sai số", fontweight="bold")
    out += _save(fig, "mlp_architecture_tuning", run_id, "evaluation", dpi)
    return out
