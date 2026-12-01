# Evaluation Phase — Đánh giá 4 Mô hình, 5-Fold CV & Tuning (`docs/Evaluation_Phase.md`)

## 1. Purpose — Mục đích

Giai đoạn đánh giá (`src/evaluate.py`, `src/model_summary.py`) mở khóa tập `Test` **một lần duy nhất** để so sánh công bằng 4 mô hình trên 5 chỉ số hồi quy (`MSE`, `RMSE`, `MAE`, `MAPE`, `R²`), bổ sung `Max_Error` và `RMSLE`; chạy **5-Fold Cross-Validation** và **tuning 4 kiến trúc MLP** trên tập Train; đồng thời sinh chẩn đoán thống kê (Model Summary).

## 2. Input — Output

### Input

| Thành phần | Mô tả |
|---|---|
| `models/*` | MLP và 3 mô hình đối chiếu đã huấn luyện |
| `X_test_scaled` `(292, 301)`, `y_test_usd` | Tập Test (`292` mẫu) |
| `config.yaml -> tuning_and_cv` | `k_folds = 5`, `cv_epochs = 120`, 4 kiến trúc ứng viên |

### Output

| Thành phần | Mô tả |
|---|---|
| `reports/metrics/test_metrics_comparison.csv`, `metrics_summary.csv` (+ bản sao `reports/metrics_summary.csv`) | Chỉ số Test (và Train) của 4 mô hình |
| `reports/metrics/kfold_cross_validation.csv`, `kfold_error_analysis.csv` | 5-Fold CV và mẫu sai nhiều nhất từng fold |
| `reports/metrics/mlp_architecture_tuning.csv` | Tuning 4 kiến trúc MLP |
| `reports/metrics/model_summary.csv/.txt/.json`, `docs/Model_Summary.md` | Chẩn đoán statsmodels-like cho 7 mô hình |
| `reports/predictions/test_predictions_{run_id}.csv`, `test_predictions_latest.csv` | Dự đoán, phần dư, AbsError, APE từng mẫu |
| `reports/metrics/evaluation_{run_id}.json`, `evaluation_latest.json` | Kết quả tổng hợp và danh sách tệp sinh ra |
| `reports/figures/*.png` (10 biểu đồ đánh giá) | Actual vs Predicted, phần dư, so sánh MSE/MAE/MAPE/R², K-Fold, tuning |
| `reports/metrics/experiment_history.csv`, `docs/experiment_logs.csv` | Một dòng/mô hình/lần chạy (`Run_ID`) |

## 3. How to do — Quy trình thực hiện

```text
 models/ + Test (292)  -> dự đoán (thang log1p) -> expm1 -> USD -> 6 chỉ số (+RMSLE) cho Train và Test
 Train (1168) -> 5-Fold: mỗi fold fit riêng Imputer/Scaler/OneHot -> huấn luyện 4 mô hình + 3 biến thể MLP -> chỉ số USD
 Train_sub/Val -> 4 kiến trúc MLP -> bảng tuning (Train/Val/Test chỉ để báo cáo; so sánh chính theo CV)
 Phần dư Train (log1p) -> Log-Likelihood, AIC, BIC, Durbin-Watson, Jarque-Bera, Ljung-Box, Heteroskedasticity
```

## 4. Evaluation metrics — Kết quả (Run `20261129_115432_0837b3`)

### 4.1. Tập Test (292 mẫu, USD)

| Model | MSE | RMSE | MAE | MAPE | R2 | Max_Error | Training_Time_Sec | Prediction_Time_Sec | RMSLE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP Regression | 707,274,319 | 26,595 | 15,563 | 9.0798 | 0.9078 | 219,460 | 2.8308 | 0.0017 | 0.1312 |
| Linear Regression | 524,508,114 | 22,902 | 15,076 | 9.2191 | 0.9316 | 119,187 | 0.0238 | 0.0002 | 0.1321 |
| Decision Tree | 2,052,631,258 | 45,306 | 27,102 | 15.6054 | 0.7324 | 304,141 | 0.0134 | 0.0002 | 0.2077 |
| Random Forest | 1,457,618,279 | 38,179 | 20,047 | 11.7208 | 0.8100 | 378,024 | 0.1735 | 0.0089 | 0.1705 |

- Thứ hạng theo **RMSLE**: MLP Regression > Linear Regression > Random Forest > Decision Tree; theo **RMSE**: Linear Regression > MLP Regression > Random Forest > Decision Tree; theo **R²**: Linear Regression > MLP Regression > Random Forest > Decision Tree; theo **MAPE**: MLP Regression > Linear Regression > Random Forest > Decision Tree.
- Tốt nhất theo từng chỉ số: MSE → `Linear Regression`, MAE → `Linear Regression`, MAPE → `MLP Regression` (9.08%), R² → `Linear Regression` (0.9316), RMSLE → `MLP Regression` (0.1312).
- MLP đứng đầu RMSLE và MAPE nhưng chênh Linear Regression chỉ `0.0009` RMSLE; Linear Regression lại thấp hơn về RMSE/MAE và có R² cao nhất. Với `292` mẫu Test, hai mô hình này gần như hòa.

### 4.2. Train so với Test (mức overfitting)

| Model | Train_R2 | Test_R2 | Train_RMSE | Test_RMSE | Train_MAPE | Test_MAPE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP Regression | 0.9620 | 0.9078 | 15,058 | 26,595 | 5.1795 | 9.0798 |
| Linear Regression | 0.9494 | 0.9316 | 17,372 | 22,902 | 6.3808 | 9.2191 |
| Decision Tree | 0.8913 | 0.7324 | 25,459 | 45,306 | 10.1422 | 15.6054 |
| Random Forest | 0.9198 | 0.8100 | 21,877 | 38,179 | 6.8767 | 11.7208 |

### 4.3. 5-Fold Cross-Validation (chỉ trên Train; fit bộ biến đổi riêng từng fold)

| Model | CV_RMSE_Mean | CV_MAE_Mean | CV_MAPE_Mean | CV_R2_Mean | CV_R2_Std | CV_RMSLE_Mean | CV_RMSLE_Std | CV_Max_Error_Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 34,068 | 19,212 | 10.6117 | 0.8049 | 0.0203 | 0.1539 | 0.0148 | 382,304 |
| MLP Regression | 36,522 | 16,716 | 9.4851 | 0.7518 | 0.1719 | 0.1386 | 0.0258 | 799,498 |
| Decision Tree | 42,371 | 26,552 | 15.1113 | 0.6977 | 0.0537 | 0.2032 | 0.0206 | 503,761 |
| Linear Regression | 53,026 | 18,492 | 10.8951 | 0.3514 | 0.8194 | 0.1659 | 0.0254 | 1,853,669 |

- Thứ hạng theo **CV R²**: Random Forest > MLP Regression > Decision Tree > Linear Regression; theo **CV RMSLE**: MLP Regression > Random Forest > Linear Regression > Decision Tree.
- Độ lệch chuẩn R² giữa các fold rất khác nhau: MLP Regression ±0.1719, Linear Regression ±0.8194, Decision Tree ±0.0537, Random Forest ±0.0203.

**R² từng fold** (`kfold_error_analysis.csv`):

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MLP Regression | 0.8451 | 0.6153 | 0.4838 | 0.9054 | 0.9097 |
| Linear Regression | 0.8983 | 0.4335 | -1.2532 | 0.8414 | 0.8373 |
| Decision Tree | 0.6763 | 0.7479 | 0.6078 | 0.7010 | 0.7555 |
| Random Forest | 0.8181 | 0.7935 | 0.7701 | 0.8228 | 0.8198 |

**Mẫu sai nhiều nhất của mỗi mô hình** (`Id = Worst_Row_Index + 1`):

| Model | Fold | Fold_R2 | Max_Error | Worst_Row_Index | Id | Worst_GrLivArea | Worst_Actual | Worst_Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP Regression | 3 | 0.4838 | 799,498 | 1,298 | 1,299 | 5,642 | 160,000 | 959,498 |
| Linear Regression | 3 | -1.2532 | 1,853,669 | 1,298 | 1,299 | 5,642 | 160,000 | 2,013,669 |
| Decision Tree | 3 | 0.6078 | 503,761 | 1,182 | 1,183 | 4,476 | 745,000 | 241,239 |
| Random Forest | 3 | 0.7701 | 382,304 | 1,182 | 1,183 | 4,476 | 745,000 | 362,696 |

**Giải thích (đã đối chiếu số liệu trên):** các dòng `Id = 524` và `Id = 1299` (`GrLivArea` = 4.676 và 5.642 ft², giá thật $184,750 và $160,000) là hai ngoại lai nổi tiếng của Ames, nằm trong Train. Khi chúng rơi vào tập validation của một fold, mô hình ngoại suy theo diện tích và dự đoán rất cao: Linear Regression dự đoán $2,013,669 cho căn 1299 nên R² fold đó là -1.253; MLP dự đoán $959,498 cho cùng căn. Random Forest bị chặn bởi giá trị lá trong Train nên ổn định (R² từng fold 0.770–0.823). Vì vậy R² thang USD của Linear/MLP trong CV phản ánh độ nhạy với ngoại lai hơn là chất lượng dự đoán thông thường; **RMSLE** (sai số tương đối) ổn định hơn và là chỉ số nên dùng để so sánh.

### 4.4. Tuning 4 kiến trúc MLP

| Architecture | Total_Params | Train_MSE | Val_MSE | Test_RMSE | Test_R2 | CV_R2_Mean | CV_RMSLE_Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP_Small (301->64->32->1) | 21,441 | 170,815,234 | 608,480,898 | 24,763 | 0.9201 | 0.6359 | 0.1419 |
| MLP_Baseline (301->128->64->32->1) | 49,025 | 118,435,347 | 659,072,324 | 26,595 | 0.9078 | 0.7518 | 0.1386 |
| MLP_Wide (301->256->128->1) | 110,337 | 146,781,408 | 641,886,525 | 27,991 | 0.8979 | 0.8257 | 0.1339 |
| MLP_Deep (301->256->128->64->32->1) | 120,577 | 114,441,764 | 697,706,351 | 31,244 | 0.8727 | 0.8661 | 0.1275 |

- Theo **CV R²**: MLP_Deep > MLP_Wide > MLP_Baseline > MLP_Small; theo **CV RMSLE**: MLP_Deep > MLP_Wide > MLP_Baseline > MLP_Small; theo **Test R²**: MLP_Small > MLP_Baseline > MLP_Wide > MLP_Deep.
- Theo tiêu chí chính (CV), kiến trúc tốt nhất là `MLP_Deep`, nhưng theo Test R² lại là `MLP_Small`: thứ hạng bị đảo ngược. Chênh lệch CV RMSLE giữa hạng 1 và `MLP_Baseline` là 0.0111, nhỏ hơn độ lệch chuẩn giữa các fold của MLP (0.0258), nên chưa đủ bằng chứng để kết luận. Bài giữ `MLP_Baseline` (cấu hình ban đầu) làm mô hình chính để so sánh với 3 baseline; nếu muốn chọn theo CV, cần huấn luyện lại `MLP_Deep` và đánh giá một lần duy nhất trên Test (không chọn theo Test).

### 4.5. Chẩn đoán phần dư (Train, thang log1p)

| Model | Durbin_Watson | Jarque_Bera_JB | Residual_Skew | Residual_Kurtosis | Heteroskedasticity_H |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MLP Regression | 1.8679 | 28,393 | -2.2720 | 26.7230 | 0.9622 |
| Linear Regression | 2.0393 | 6,114 | -0.9466 | 14.0474 | 0.8523 |
| Decision Tree | 2.0159 | 368.5868 | -0.5971 | 5.4795 | 0.8260 |
| Random Forest | 2.0071 | 2,196 | -0.9154 | 9.4632 | 0.9006 |

- Durbin-Watson xấp xỉ 2 ở cả 4 mô hình (không có tự tương quan bậc 1 đáng kể).
- Jarque-Bera rất lớn và kurtosis cao (MLP: 26.7) cho thấy phần dư có **đuôi dày** — do một số ít căn nhà ngoại lai; giả định phần dư Gauss không thỏa mãn.

### 4.6. Ba dự đoán sai nhiều nhất của MLP trên Test

| Id | Actual_SalePrice | Pred_MLP_Regression | Residual_MLP_Regression | APE_Pct_MLP_Regression |
| :--- | ---: | ---: | ---: | ---: |
| 692.0000 | 755,000 | 535,540 | 219,460 | 29.0676 |
| 582.0000 | 253,293 | 374,505 | -121,212 | 47.8543 |
| 589.0000 | 143,000 | 261,133 | -118,133 | 82.6103 |

## 5. Used data — Dữ liệu sử dụng

| Tập dữ liệu | Số mẫu | Dùng cho |
|---|---:|---|
| Test | `292` | Chỉ số Test, dự đoán từng mẫu |
| Train | `1168` | Chỉ số Train, 5-Fold CV (fit riêng mỗi fold), chẩn đoán phần dư |
| Train_sub / Validation | `934` / `234` | Tuning kiến trúc MLP |
