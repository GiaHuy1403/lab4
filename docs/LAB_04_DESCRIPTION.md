# BÀI THỰC HÀNH LAB 04: DỰ ĐOÁN GIÁ NHÀ VỚI MẠNG NƠ-RON ĐA TẦNG (MLP REGRESSION)

> **Học phần:** Học máy (Machine Learning) · **Lab:** 04 · **Chương 5:** Introduction to Artificial Neural Networks  
> **Đề gốc:** *Practice Exercise 4 — Predicting House Prices with MLP Regression* · **Bộ dữ liệu:** Ames Housing (Kaggle *House Prices — Advanced Regression Techniques*)  
> **Bài mẫu tham chiếu:** `Lab04_ML-main` (Boston Housing). Bài này giữ nguyên khung kiến trúc, quy trình và hệ thống tài liệu, nhưng đổi sang bộ dữ liệu Ames khó hơn.

## 1. Giới thiệu

Lab04 thiết kế, huấn luyện, điều chuẩn và đánh giá **MLP Regression** dự đoán giá bán nhà `SalePrice` (USD) trên `1460` căn nhà ở Ames, Iowa với `79` đặc trưng (`36` số, `43` phân loại), theo nguyên lý **Clean Architecture**:

- **Dữ liệu & chống rò rỉ:** đọc offline `data/raw/train.csv`; chia Train/Test **trước**; imputer, scaler, one-hot encoder chỉ học trên Train; Validation tách từ Train.
- **MLP `301 → 128 → 64 → 32 → 1`** với `49,025` tham số, Adam, điều chuẩn $L_2$, Dropout, EarlyStopping.
- **Đối sánh 4 mô hình** (MLP, Linear Regression, Decision Tree, Random Forest) trên 5 chỉ số `MSE`, `RMSE`, `MAE`, `MAPE`, `R²` (bổ sung `Max_Error`, `RMSLE`), 5-Fold Cross-Validation và tuning 4 kiến trúc MLP.
- **Model Summary** kiểu statsmodels, báo cáo HTML/PDF tự sinh, 18 biểu đồ, 8 unit test.

## 2. Điểm khác biệt so với Lab04 mẫu (Boston Housing)

| Hạng mục | Lab04 mẫu (Boston) | Lab04 này (Ames) |
| :--- | :--- | :--- |
| Dữ liệu | 506 × 14, toàn số, không thiếu | 1460 × 81, số + phân loại, 7,829 ô thiếu |
| Mã hóa | `StandardScaler` | `ColumnTransformer` = Imputer + StandardScaler + **One-Hot** (301 đặc trưng) |
| Giá trị thiếu | Không có | Cột phân loại: `NA` = "không có" → mức `"None"`; cột số: median |
| Mục tiêu | `MEDV` (nghìn USD) | `SalePrice` (USD) lệch phải (`1.88`) → huấn luyện trên `log1p` |
| Chỉ số bổ sung | — | `RMSLE` (chỉ số của cuộc thi Kaggle) |
| K-Fold CV | Chuẩn hóa một lần | Imputer/scaler/encoder **fit riêng từng fold** |
| Ngoại lai | Giới hạn giá 50k | `GrLivArea > 4000 ft²` (2 ngoại lai thật: Id 524, 1299) — giữ nguyên, phân tích tác động |
| Backend MLP | PyTorch | PyTorch **hoặc** NumPy tự cài (kết quả kèm theo chạy bằng NumPy) |

## 3. Cấu trúc bàn giao

```text
Lab04_ML_Ames/
├── agents/
│   ├── LAB.md
│   ├── RULES.md
│   └── StepByStep.md
├── data/
│   ├── processed/
│   └── raw/
│       └── train.csv
├── docs/
│   ├── DecisionTreeRegression.md
│   ├── EXECUTION_GUIDE.md
│   ├── Eda_Phase.md
│   ├── Evaluation_Phase.md
│   ├── FILE_GUIDE.md
│   ├── Feature_Engineering_Phase.md
│   ├── Inference_Phase.md
│   ├── LAB_04_DESCRIPTION.md
│   ├── LAB_04_REPORT.html
│   ├── LAB_04_REPORT.md
│   ├── LAB_04_REPORT.pdf
│   ├── LinearRegression.md
│   ├── MLP Regression.md
│   ├── Model_Comparison.md
│   ├── Model_Summary.md
│   ├── Preprocessing_Phase.md
│   ├── RandomForestRegression.md
│   ├── Tests_Phase.md
│   ├── Training_Phase.md
│   └── experiment_logs.csv
├── logs/
├── models/
│   ├── decision_tree.pkl
│   ├── linear_regression.pkl
│   ├── mlp_regression.npz
│   ├── mlp_training_history.csv
│   ├── mlp_training_history.json
│   ├── preprocessor.pkl
│   ├── random_forest.pkl
│   └── training_metadata.json
├── notebooks/
│   └── lab04.ipynb
├── progress_results/
├── reports/
│   ├── figures/
│   │   ├── *.png   # 18 biểu đồ
│   │   ├── 20261129_115252_237862/   # lịch sử theo run (eda|training|evaluation)
│   │   ├── 20261129_115432_0837b3/   # lịch sử theo run (eda|training|evaluation)
│   ├── metrics/
│   │   ├── acceptance_latest.json
│   │   ├── eda_correlation_matrix.csv
│   │   ├── eda_descriptive_statistics.csv
│   │   ├── eda_outlier_analysis.csv
│   │   ├── eda_summary.json
│   │   ├── experiment_history.csv
│   │   ├── kfold_cross_validation.csv
│   │   ├── kfold_error_analysis.csv
│   │   ├── metrics_summary.csv
│   │   ├── mlp_architecture_tuning.csv
│   │   ├── model_summary.csv
│   │   ├── model_summary.json
│   │   ├── model_summary.txt
│   │   └── test_metrics_comparison.csv
│   ├── predictions/
│   │   ├── test_predictions_*.csv
│   ├── LAB_04_REPORT.html
│   ├── LAB_04_REPORT.pdf
│   ├── experiment_summary.md
│   ├── metrics_summary.csv
│   ├── report_20261129_115252_237862.html
│   ├── report_20261129_115252_237862.md
│   ├── report_20261129_115252_237862.pdf
│   ├── report_20261129_115432_0837b3.html
│   ├── report_20261129_115432_0837b3.md
│   └── report_20261129_115432_0837b3.pdf
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── evaluate.py
│   ├── model.py
│   ├── model_summary.py
│   ├── pipeline.py
│   ├── preprocess.py
│   ├── report.py
│   ├── tracking.py
│   ├── train.py
│   ├── utils.py
│   └── visualize.py
├── tests/
│   ├── __init__.py
│   └── test_lab04.py
├── .gitignore
├── README.md
├── config.yaml
├── render_report.py
├── requirements.txt
└── run_lab04.py
```

## 4. Tiêu chí nghiệm thu (đạt 14/14)

| ID | Tiêu chí | Minh chứng (tự kiểm tra từ tệp kết quả) | Kết quả |
| :--- | :--- | :--- | :---: |
| AC01 | Clean Architecture | config.yaml, src/, data/, models/, reports/, docs/, notebooks/, tests/ | **PASS** |
| AC02 | Direct Local Dataset | Đọc trực tiếp data/raw/train.csv (1460 × 81), không tải qua API | **PASS** |
| AC03 | Data Integrity Audit | 36 số + 43 phân loại = 79 đặc trưng; 7,829 ô thiếu (NA phân loại = 'None'); 0 trùng lặp | **PASS** |
| AC04 | Anti-Data-Leakage | scaler_samples_seen=1168 = n_train=1168; leakage_free_verified=True | **PASS** |
| AC05 | Validation Isolation | Train_sub 934 + Val 234 = Train 1168; Test 292 khóa kín; 0 lệnh fit/train_mlp dùng X_test/y_test trong train.py & model_summary.py | **PASS** |
| AC06 | MLP Architecture & Regularization | 301→128→64→32→1 = 49,025 tham số, Adam lr=0.001, l2=0.001, dropout=0.1 | **PASS** |
| AC07 | Convergence & EarlyStopping | Best epoch 69/94 (cấu hình 300), best val MSE (log) = 0.01753 | **PASS** |
| AC08 | 4-Model Benchmarking | MLP Regression, Linear Regression, Decision Tree, Random Forest | **PASS** |
| AC09 | 5-Metric Evaluation | MSE, RMSE, MAE, MAPE (%), R² (+ Max_Error, RMSLE) trên Train và Test | **PASS** |
| AC10 | Single Figure Storage | 18 biểu đồ tại reports/figures/ + 18 bản trong reports/figures/20261129_115432_0837b3/ | **PASS** |
| AC11 | End-to-End Automation | python run_lab04.py — Run 20261129_115432_0837b3; notebooks/lab04.ipynb | **PASS** |
| AC12 | HTML/MD Report | LAB_04_REPORT.html/.md/.pdf, LAB_04_DESCRIPTION.md | **PASS** |
| AC13 | Automated Unit Tests | pytest tests/test_lab04.py: 8 passed, 0 failed | **PASS** |
| AC14 | K-Fold, Outlier & Summary | 5-Fold CV (4 mô hình), tuning 4 kiến trúc, outlier audit, model_summary.csv/.txt/.json | **PASS** |

## 5. Kết quả tóm tắt (Run `20261129_115432_0837b3`, tập Test `292` mẫu, USD)

| Model | RMSE | MAE | MAPE | R2 | Max_Error | RMSLE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP Regression | 26,595 | 15,563 | 9.0798 | 0.9078 | 219,460 | 0.1312 |
| Linear Regression | 22,902 | 15,076 | 9.2191 | 0.9316 | 119,187 | 0.1321 |
| Decision Tree | 45,306 | 27,102 | 15.6054 | 0.7324 | 304,141 | 0.2077 |
| Random Forest | 38,179 | 20,047 | 11.7208 | 0.8100 | 378,024 | 0.1705 |

MLP đứng đầu RMSLE (`0.1312`) và MAPE (`9.08%`); Linear Regression đứng đầu RMSE, MAE, R² (`0.9316`) trên Test nhưng đứng cuối CV R²; Random Forest ổn định nhất qua các fold. Chi tiết và giải thích: `docs/LAB_04_REPORT.md`, `docs/Evaluation_Phase.md`, `docs/Model_Comparison.md`.

## 6. Câu hỏi phân tích (điền vào báo cáo của bạn)

1. Vì sao huấn luyện trên `log1p(SalePrice)`? So sánh độ lệch trước/sau và ảnh hưởng tới MLP.
2. Mô hình nào thắng theo RMSLE, theo R² trên Test, theo CV? Vì sao thứ hạng không thống nhất?
3. Hai căn `Id 524`, `Id 1299` ảnh hưởng thế nào tới R² của từng mô hình trong CV? Bạn xử lý ngoại lai ra sao (và phải chọn trên Train, không dùng Test)?
4. `NA` trong `PoolQC`, `GarageType`... được mã hóa thành `"None"`. Thử đổi sang `most_frequent` rồi so sánh RMSLE: quyết định xử lý thiếu dữ liệu ảnh hưởng thế nào?
5. Tuning kiến trúc: CV và Test cho thứ hạng khác nhau. Giải thích bằng bias–variance và kích thước tập Test; bạn sẽ chọn kiến trúc nào và dựa vào đâu?

## 7. Chạy nhanh

```bash
pip install -r requirements.txt
python run_lab04.py
pytest tests/test_lab04.py -v
```
