# BÁO CÁO THỰC HÀNH LAB 04: DỰ ĐOÁN GIÁ NHÀ VỚI MẠNG NƠ-RON ĐA TẦNG (MULTILAYER PERCEPTRON REGRESSION)

- **Học phần:** Học máy (Machine Learning) – Trường Đại học Giao thông Vận tải TP.HCM (UTH)
- **Chủ đề:** Chương 5 – Mạng Nơ-ron Nhân tạo (Artificial Neural Networks – Practice Exercise 4: Predicting House Prices)
- **Phiên thực nghiệm (Run ID):** `20261202_002538_0f8dbb` (Trạng thái: **SUCCESS**) · Sinh lúc 2026-12-02 00:30
- **Bộ dữ liệu chuẩn:** Ames Housing Dataset (Kaggle House Prices - Advanced Regression Techniques) (`data/raw/train.csv` – 1460 mẫu, 79 đặc trưng, biến mục tiêu `SalePrice` đơn vị USD)
- **Backend MLP:** PyTorch (torch.nn.Module) · Seed 42
- **Sinh viên thực hiện:** ……………………………… · **MSSV:** ………………

## 1. Mục tiêu bài thực hành
1. Nắm vững cơ sở lý thuyết Chương 5: nơ-ron nhân tạo, lan truyền thuận, hàm kích hoạt (`ReLU`, `Linear`), lan truyền ngược và bộ tối ưu `Adam`.
2. Xây dựng pipeline hồi quy hoàn chỉnh theo **Clean Architecture** (`config.yaml`, `data/`, `src/`, `models/`, `reports/`, `docs/`, `tests/`).
3. **Chống rò rỉ dữ liệu:** chia `Train` (1168) / `Test` (292) trước khi `fit` bộ biến đổi; tách `Validation` (234) từ `Train`.
4. Đối sánh `MLP Regression` với `Linear Regression`, `Decision Tree`, `Random Forest` bằng 5 chỉ số (`MSE`, `RMSE`, `MAE`, `MAPE`, `R²`; bổ sung `RMSLE`), 5-Fold Cross-Validation và tuning 4 kiến trúc MLP.
5. Trích xuất Model Summary (AIC, BIC, Durbin-Watson, Jarque-Bera...) và tự động hóa toàn bộ bằng `python run_lab04.py`.

## 2. Bảng lộ trình thực thi chuẩn hóa (Execution Roadmap)
| Bước | Mô-đun | Đầu vào | Đầu ra chính |
| :--- | :--- | :--- | :--- |
| 1. DATA LOADING | `src/data_loader.py` | `data/raw/train.csv` | Báo cáo kiểm toán (1460 × 81) |
| 2. EDA | `src/eda.py` | DataFrame gốc | `eda_*.csv/json`, 4 biểu đồ EDA |
| 3. PREPROCESSING | `src/preprocess.py` | DataFrame gốc | `models/preprocessor.pkl`, `data/processed/*` |
| 4. TRAINING | `src/train.py` | Tập Train đã chuẩn hóa | `models/*`, `training_metadata.json`, 4 biểu đồ huấn luyện |
| 5. EVALUATION | `src/evaluate.py`, `src/model_summary.py` | Mô hình + Test | `reports/metrics/*`, `reports/predictions/*`, `docs/Model_Summary.md`, 10 biểu đồ |
| 6. REPORTING | `src/report.py`, `render_report.py` | Toàn bộ kết quả | `docs/LAB_04_REPORT.md/html/pdf`, `reports/experiment_summary.md` |

## 3. Kiến trúc hệ thống (System Architecture)
```text
data/raw/train.csv (1460 x 81)
        |  chia 80/20 (random_state=42)
        v
 Train 1168 ---------------------------------- Test 292 (khóa kín tới bước đánh giá)
   | fit Imputer + StandardScaler + OneHot (chỉ trên Train)      | chỉ transform
   v                                                             v
 Train_sub 934 -> MLP.fit  /  Val 234 -> EarlyStopping     đánh giá 4 mô hình (USD)
```

## 4. Cơ sở lý thuyết & Phân tích toán học
### 4.1. Lan truyền thuận (Forward Propagation) và Kiến trúc MLP `301 → 128 → 64 → 32 → 1`
$$\mathbf{a}^{(l)} = \text{ReLU}(\mathbf{a}^{(l-1)}\mathbf{W}^{(l)} + \mathbf{b}^{(l)}), \qquad \hat{y} = \mathbf{a}^{(L-1)}\mathbf{W}^{(L)} + b^{(L)}$$
Mạng có **49,025 tham số** huấn luyện bằng Adam ($\eta = 0.001$), điều chuẩn $L_2$ ($\lambda = 0.001$), Dropout $0.1$, EarlyStopping (patience 25).
### 4.2. Chuẩn hóa Z-Score chống Data Leakage & hệ thống chỉ số
$$z = \frac{x - \mu_{train}}{\sigma_{train}}, \quad \text{MAPE} = \frac{100}{N}\sum\left|\frac{y-\hat{y}}{y}\right|, \quad \text{RMSLE} = \sqrt{\frac{1}{N}\sum(\ln(1+y)-\ln(1+\hat{y}))^2}$$

## 5. Nội dung chi tiết và Kết quả thực nghiệm
### 5.1. Quản lý dữ liệu chuẩn & Phân tích khám phá (Data Loading & EDA)
- **1460 mẫu × 81 cột:** 36 đặc trưng số, 43 đặc trưng phân loại; 7,829 ô thiếu ở 19 cột; 0 dòng trùng lặp.
- **Cột thiếu nhiều nhất:** `PoolQC` (1453), `MiscFeature` (1406), `Alley` (1369), `Fence` (1179), `MasVnrType` (872), `FireplaceQu` (690). Ở Ames, `NA` trong cột phân loại nghĩa là "không có" (không hồ bơi, hàng rào, hầm...), nên được mã hóa thành mức `"None"`.
- **Độ lệch `SalePrice`:** 1.883 → `log1p`: 0.121.
- **Tương quan Pearson mạnh nhất:** `OverallQual` (r = +0.791), `GrLivArea` (r = +0.709), `GarageCars` (r = +0.640), `GarageArea` (r = +0.623), `TotalBsmtSF` (r = +0.614), `1stFlrSF` (r = +0.606).
- **Ngoại lai (chỉ kiểm toán, không xóa dòng):** 4 dòng có `GrLivArea` > 4000 ft²: (4,676 ft², $184,750), (4,316 ft², $755,000), (4,476 ft², $745,000), (5,642 ft², $160,000).

| Feature | IQR_Outlier_Count | IQR_Outlier_Pct | ZScore_gt3_Count |
| :--- | ---: | ---: | ---: |
| EnclosedPorch | 208 | 14.2500 | 51 |
| BsmtFinSF2 | 167 | 11.4400 | 50 |
| OverallCond | 125 | 8.5600 | 28 |
| ScreenPorch | 116 | 7.9500 | 55 |
| LotFrontage | 88 | 7.3300 | 12 |
| MSSubClass | 103 | 7.0500 | 30 |

![target_distribution](../reports/figures/target_distribution.png)
![correlation_heatmap](../reports/figures/correlation_heatmap.png)
![feature_distributions](../reports/figures/feature_distributions.png)
![feature_target_relationships](../reports/figures/feature_target_relationships.png)

### 5.2. Tiền xử lý nghiêm ngặt chống Data Leakage
Train **1168** (Train_sub 934 + Validation 234) / Test **292**; `scaler_samples_seen = 1168`, `leakage_free_verified = True`; 79 đặc trưng thô → **301** đặc trưng sau One-Hot; cột số bị loại do thiếu > 40%: 0.

![train_val_test_split](../reports/figures/train_val_test_split.png)

### 5.3. Huấn luyện MLP Regression & hội tụ EarlyStopping
Kiến trúc `301 → 128 → 64 → 32 → 1`; dừng ở epoch **46**/300, tốt nhất tại epoch **21** (val MSE thang log = 0.01679). Thời gian huấn luyện (giây): MLP Regression: 30.4212, Linear Regression: 0.0976, Decision Tree: 0.0318, Random Forest: 0.3776.

![mlp_training_loss_curve](../reports/figures/mlp_training_loss_curve.png)
![mlp_train_vs_val_loss](../reports/figures/mlp_train_vs_val_loss.png)
![training_time_comparison](../reports/figures/training_time_comparison.png)

### 5.4. Đối sánh thực nghiệm 4 mô hình trên tập Test (292 mẫu, USD)
| Model | MSE | RMSE | MAE | MAPE | R2 | Max_Error | Training_Time_Sec | Prediction_Time_Sec | RMSLE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP Regression | 991,294,139 | 31,485 | 16,534 | 9.2781 | 0.8708 | 343,759 | 30.4212 | 0.0017 | 0.1365 |
| Linear Regression | 524,508,114 | 22,902 | 15,076 | 9.2191 | 0.9316 | 119,187 | 0.0976 | 0.0005 | 0.1321 |
| Decision Tree | 2,052,631,258 | 45,306 | 27,102 | 15.6054 | 0.7324 | 304,141 | 0.0318 | 0.0008 | 0.2077 |
| Random Forest | 1,457,618,279 | 38,179 | 20,047 | 11.7208 | 0.8100 | 378,024 | 0.3776 | 0.0517 | 0.1705 |

![actual_vs_predicted_all](../reports/figures/actual_vs_predicted_all.png)
![actual_vs_predicted_mlp](../reports/figures/actual_vs_predicted_mlp.png)
![residual_plot_all](../reports/figures/residual_plot_all.png)
![residual_distribution_all](../reports/figures/residual_distribution_all.png)
![model_comparison_mse](../reports/figures/model_comparison_mse.png)
![model_comparison_mae](../reports/figures/model_comparison_mae.png)
![model_comparison_mape](../reports/figures/model_comparison_mape.png)
![model_comparison_r2](../reports/figures/model_comparison_r2.png)

**5-Fold Cross-Validation** (imputer/scaler/encoder fit riêng từng fold, chỉ trên Train):

| Model | CV_RMSE_Mean | CV_MAE_Mean | CV_MAPE_Mean | CV_R2_Mean | CV_R2_Std | CV_RMSLE_Mean | CV_RMSLE_Std | CV_Max_Error_Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP Regression | 30,874 | 16,627 | 9.4420 | 0.8335 | 0.0787 | 0.1351 | 0.0164 | 497,648 |
| Random Forest | 34,068 | 19,212 | 10.6115 | 0.8049 | 0.0203 | 0.1539 | 0.0148 | 382,304 |
| Decision Tree | 42,371 | 26,552 | 15.1113 | 0.6977 | 0.0537 | 0.2032 | 0.0206 | 503,761 |
| Linear Regression | 53,026 | 18,492 | 10.8951 | 0.3514 | 0.8194 | 0.1659 | 0.0254 | 1,853,669 |

![kfold_cv_comparison](../reports/figures/kfold_cv_comparison.png)

**Tuning 4 kiến trúc MLP** (so sánh chính theo CV; các cột Test chỉ để báo cáo):

| Architecture | Total_Params | Train_MSE | Val_MSE | Test_RMSE | Test_R2 | CV_R2_Mean | CV_RMSLE_Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP_Small (301->64->32->1) | 21,441 | 135,677,464 | 881,681,415 | 31,828 | 0.8679 | 0.6964 | 0.1378 |
| MLP_Baseline (301->128->64->32->1) | 49,025 | 206,416,745 | 736,423,322 | 31,485 | 0.8708 | 0.8335 | 0.1351 |
| MLP_Wide (301->256->128->1) | 110,337 | 113,388,244 | 734,760,740 | 28,751 | 0.8922 | 0.7798 | 0.1439 |
| MLP_Deep (301->256->128->64->32->1) | 120,577 | 255,266,771 | 759,157,656 | 30,736 | 0.8768 | 0.8127 | 0.1323 |

![mlp_architecture_tuning](../reports/figures/mlp_architecture_tuning.png)

**Model Summary** (thống kê trên phần dư Train thang `log1p`; AIC/BIC của MLP và cây chỉ mang tính tham khảo vì số tham số lớn hơn số mẫu):

| Model | No_Parameters | Log_Likelihood | AIC | BIC | F_Statistic | Train_R2 | Adj_R2 | Test_R2 | Durbin_Watson | Jarque_Bera_JB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP Regression | 49,025 | 1,221 | 95,607 | 343,823 | 57.7820 | 0.9476 | 0.9361 | 0.8708 | 1.9612 | 6,131 |
| Linear Regression | 302 | 1,134 | -1,664 | -135.3798 | 49.3617 | 0.9494 | 0.9258 | 0.9316 | 2.0393 | 6,114 |
| Decision Tree | 117 | 700.5306 | -1,167 | -574.6846 | 21.9820 | 0.8913 | 0.8440 | 0.7324 | 2.0159 | 368.5868 |
| Random Forest | 35,448 | 1,045 | 68,806 | 248,281 | 41.9565 | 0.9198 | 0.9135 | 0.8100 | 2.0071 | 2,196 |
| MLP_Small (301->64->32->1) | 21,441 | 1,249 | 40,384 | 148,940 | 60.7284 | 0.9522 | 0.9390 | 0.8679 | 1.9363 | 16,317 |
| MLP_Wide (301->256->128->1) | 110,337 | 1,372 | 217,930 | 776,571 | 75.6215 | 0.9601 | 0.9506 | 0.8922 | 1.9542 | 26,830 |
| MLP_Deep (301->256->128->64->32->1) | 120,577 | 1,256 | 238,641 | 849,129 | 61.5083 | 0.9403 | 0.9398 | 0.8768 | 2.0715 | 11,525 |

**Nhận xét dựa trên số liệu:**
1. **Biến đổi log:** độ lệch `SalePrice` giảm từ 1.88 xuống 0.12 sau `log1p`; MLP được huấn luyện trên thang log và đổi về USD khi đánh giá.
2. **Tập Test (292 mẫu):** thứ hạng theo RMSLE: Linear Regression > MLP Regression > Random Forest > Decision Tree; theo RMSE: Linear Regression > MLP Regression > Random Forest > Decision Tree; theo R²: Linear Regression > MLP Regression > Random Forest > Decision Tree. MLP: RMSLE 0.1365, R² 0.8708, RMSE $31,485, MAPE 9.28%.
3. **Chênh lệch giữa hạng 1 và hạng 2 theo RMSLE (0.0044) nhỏ hơn độ lệch chuẩn CV của Linear Regression** nên coi là gần như hòa; không nên kết luận mô hình nào hơn chỉ dựa vào một lần chia Test.
4. **5-Fold CV (thang USD):** thứ hạng theo R²: MLP Regression > Random Forest > Decision Tree > Linear Regression; theo RMSLE: MLP Regression > Random Forest > Linear Regression > Decision Tree.
5. **Độ biến thiên lớn giữa các fold:** Linear Regression (R² = 0.351 ± 0.819). R² thang USD bị chi phối bởi vài căn ngoại lai; RMSLE (sai số tương đối) ổn định hơn. Sai số lớn nhất: Linear Regression, fold 3, dòng 1298 / Id 1299 (GrLivArea 5,642 ft², giá thật $160,000, dự đoán $2,013,669) — xem `reports/metrics/kfold_error_analysis.csv`.
6. **Hội tụ:** val_loss thấp nhất tại epoch 21 (0.01679); tại epoch cuối 46: train_loss=0.00820 (Dropout bật), val_loss=0.02075. EarlyStopping khôi phục trọng số epoch 21.
7. **Tuning kiến trúc:** theo CV R² tốt nhất là MLP_Baseline (301->128->64->32->1) (0.8335); theo Test R² tốt nhất là MLP_Wide (301->256->128->1) (0.8922). Hai tiêu chí cho kết quả khác nhau; bài lấy CV làm tiêu chí chính nhưng giữ `MLP_Baseline` (cấu hình ban đầu) làm mô hình chính để so với 3 baseline. Nếu chọn theo CV cần huấn luyện lại kiến trúc đó và đánh giá một lần duy nhất trên Test; chênh lệch CV RMSLE giữa các kiến trúc (0.0116) cũng chỉ cỡ độ lệch chuẩn giữa các fold (0.0164).

### 5.5. Danh mục biểu đồ thực nghiệm hợp nhất (`reports/figures/`)
18 biểu đồ được lưu kép tại `reports/figures/<tên>.png` (bản mới nhất) và `reports/figures/20261202_002538_0f8dbb/<eda|training|evaluation>/<tên>.png` (lịch sử theo phiên): `target_distribution`, `correlation_heatmap`, `feature_distributions`, `feature_target_relationships`, `train_val_test_split`, `mlp_training_loss_curve`, `mlp_train_vs_val_loss`, `training_time_comparison`, `actual_vs_predicted_all`, `actual_vs_predicted_mlp`, `residual_plot_all`, `residual_distribution_all`, `model_comparison_mse`, `model_comparison_mae`, `model_comparison_mape`, `model_comparison_r2`, `kfold_cv_comparison`, `mlp_architecture_tuning`.

## 6. Kiểm thử và kiểm toán chất lượng (Quality Assurance)
Đạt **14/14** tiêu chí nghiệm thu (tự kiểm tra từ tệp kết quả):

| ID | Tiêu chí | Kết quả | Minh chứng |
| :--- | :--- | :---: | :--- |
| AC01 | Clean Architecture | **PASS** | config.yaml, src/, data/, models/, reports/, docs/, notebooks/, tests/ |
| AC02 | Direct Local Dataset | **PASS** | Đọc trực tiếp data/raw/train.csv (1460 × 81), không tải qua API |
| AC03 | Data Integrity Audit | **PASS** | 36 số + 43 phân loại = 79 đặc trưng; 7,829 ô thiếu (NA phân loại = 'None'); 0 trùng lặp |
| AC04 | Anti-Data-Leakage | **PASS** | scaler_samples_seen=1168 = n_train=1168; leakage_free_verified=True |
| AC05 | Validation Isolation | **PASS** | Train_sub 934 + Val 234 = Train 1168; Test 292 khóa kín; 0 lệnh fit/train_mlp dùng X_test/y_test trong train.py & model_summary.py |
| AC06 | MLP Architecture & Regularization | **PASS** | 301→128→64→32→1 = 49,025 tham số, Adam lr=0.001, l2=0.001, dropout=0.1 |
| AC07 | Convergence & EarlyStopping | **PASS** | Best epoch 21/46 (cấu hình 300), best val MSE (log) = 0.01679 |
| AC08 | 4-Model Benchmarking | **PASS** | MLP Regression, Linear Regression, Decision Tree, Random Forest |
| AC09 | 5-Metric Evaluation | **PASS** | MSE, RMSE, MAE, MAPE (%), R² (+ Max_Error, RMSLE) trên Train và Test |
| AC10 | Single Figure Storage | **PASS** | 18 biểu đồ tại reports/figures/ + 18 bản trong reports/figures/20261202_002538_0f8dbb/ |
| AC11 | End-to-End Automation | **PASS** | python run_lab04.py — Run 20261202_002538_0f8dbb; notebooks/lab04.ipynb |
| AC12 | HTML/MD Report | **PASS** | LAB_04_REPORT.html/.md/.pdf, LAB_04_DESCRIPTION.md |
| AC13 | Automated Unit Tests | **PASS** | pytest tests/test_lab04.py: 8 passed, 0 failed |
| AC14 | K-Fold, Outlier & Summary | **PASS** | 5-Fold CV (4 mô hình), tuning 4 kiến trúc, outlier audit, model_summary.csv/.txt/.json |

## 7. Kết luận
- **Tập Test (292 mẫu):** thứ hạng theo RMSLE: Linear Regression > MLP Regression > Random Forest > Decision Tree; theo RMSE: Linear Regression > MLP Regression > Random Forest > Decision Tree; theo R²: Linear Regression > MLP Regression > Random Forest > Decision Tree. MLP: RMSLE 0.1365, R² 0.8708, RMSE $31,485, MAPE 9.28%.
- **Chênh lệch giữa hạng 1 và hạng 2 theo RMSLE (0.0044) nhỏ hơn độ lệch chuẩn CV của Linear Regression** nên coi là gần như hòa; không nên kết luận mô hình nào hơn chỉ dựa vào một lần chia Test.
- **5-Fold CV (thang USD):** thứ hạng theo R²: MLP Regression > Random Forest > Decision Tree > Linear Regression; theo RMSLE: MLP Regression > Random Forest > Linear Regression > Decision Tree.
- **Giới hạn cần nêu khi nộp bài:** MLP chạy bằng backend `torch` (kết quả có thể chênh nhẹ so với PyTorch); Test chỉ có 292 mẫu; chưa tinh chỉnh siêu tham số cây/rừng, chưa thử feature engineering hay loại ngoại lai.

## 8. Tài liệu tham khảo
1. Chapter 5 – Artificial Neural Networks (slide môn Học máy, UTH) và đề `Practice exercise 4`.
2. D. De Cock (2011), *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*, Journal of Statistics Education.
3. Kaggle, *House Prices – Advanced Regression Techniques* (`train.csv`).
4. Kingma & Ba (2015), *Adam: A Method for Stochastic Optimization*; Srivastava et al. (2014), *Dropout*.
