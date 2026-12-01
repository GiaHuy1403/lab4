# THỰC HÀNH 4 (LAB04): HỒI QUY MẠNG NƠ-RON ĐA TẦNG — DỰ ĐOÁN GIÁ NHÀ AMES
**(MLP Regression: House Prices — Advanced Regression Techniques)**

## 1. Phát biểu bài toán
Cho thông tin chi tiết về các căn nhà ở Ames (Iowa): diện tích, chất lượng xây dựng, năm xây, khu phố, garage, tầng hầm... hãy xây dựng **Multilayer Perceptron (MLP) Regression** dự đoán giá bán `SalePrice` (USD) và đối chiếu với các thuật toán hồi quy truyền thống (Practice Exercise 4).

## 2. Bộ dữ liệu
**House Prices — Advanced Regression Techniques** (Kaggle, dữ liệu Ames Housing của Dean De Cock): `data/raw/train.csv` gồm **1460 mẫu × 81 cột** (`Id`, 79 đặc trưng, `SalePrice`).

| Điểm khác Boston | Hệ quả khi xử lý |
| :--- | :--- |
| 79 đặc trưng, **43 cột phân loại** | One-Hot (`handle_unknown="ignore"`) → 301 cột đầu vào |
| 7,829 ô thiếu; `NA` phân loại = "không có" | Mức `"None"` cho cột phân loại; median cho cột số (fit trên Train) |
| `SalePrice` lệch phải (skew `1.88`) | Huấn luyện trên `log1p`, đánh giá về USD |
| Ngoại lai `GrLivArea > 4000` | Chỉ kiểm toán IQR/Z-Score, không xóa dòng |
| Số đặc trưng ≈ số mẫu | $L_2$ + Dropout + EarlyStopping bắt buộc |

## 3. Các mô hình
1. **MLP Regression** (trọng tâm): `301 → 128 → 64 → 32 → 1`, ReLU, Dropout 0.1, Adam (lr 0.001), $L_2$ = 0.001, EarlyStopping (patience 25).
2. **Linear Regression** (OLS), 3. **Decision Tree** (`max_depth = 6`), 4. **Random Forest** (`n_estimators = 100`, `max_features = "sqrt"`).

## 4. Sáu nhiệm vụ của đề
1. Import thư viện cần thiết.
2. Nạp và tiền xử lý dữ liệu (chia Train/Test, chuẩn hóa chống rò rỉ, tách Validation).
3. Tạo mô hình MLP.
4. Huấn luyện mô hình (EarlyStopping trên Validation; cấm đưa Test vào `fit`).
5. Đánh giá mô hình trên Test: `MSE`, `RMSE`, `MAE`, `MAPE`, `R²` (+ `Max_Error`, `RMSLE`).
6. So sánh với Linear Regression, Decision Tree, Random Forest; 5-Fold CV; tuning kiến trúc; phân tích kết quả.

## 5. Sản phẩm bàn giao
Pipeline `python run_lab04.py`, `config.yaml`, 8 unit test, notebook `notebooks/lab04.ipynb`, 18 biểu đồ, `reports/metrics/*`, báo cáo `docs/LAB_04_REPORT.md|html|pdf` và bộ tài liệu `docs/`.
