# HƯỚNG DẪN QUY TRÌNH TỪNG BƯỚC & BÀN GIAO DỰ ÁN (STEP-BY-STEP WORKFLOW)

## 1. Bảng ánh xạ từ Lab04 mẫu (Boston) sang Lab04 Ames

| Thành phần | Lab04 mẫu (Boston Housing) | Lab04 này (Ames Housing) | Lý do |
|---|---|---|---|
| **Bài toán** | Hồi quy `MEDV` (nghìn USD) | Hồi quy `SalePrice` (USD, lệch phải) | Huấn luyện trên `log1p`, đánh giá về USD |
| **Dữ liệu** | `data/raw/boston_housing.csv` (506 × 14) | `data/raw/train.csv` (1460 × 81) | Bộ dữ liệu Kaggle House Prices |
| **Tiền xử lý** | `StandardScaler` | `ColumnTransformer`: median + StandardScaler (số), `"None"` + One-Hot (phân loại) | Dữ liệu có 43 cột phân loại và 7,829 ô thiếu |
| **MLP** | `13 → 32 → 16 → 1` | `301 → 128 → 64 → 32 → 1` | Đầu vào lớn hơn nhiều sau One-Hot |
| **Mô hình đối chiếu** | Linear, Decision Tree, Random Forest | Giống | Đúng Task 6 của đề |
| **Chỉ số** | `MSE`, `RMSE`, `MAE`, `MAPE`, `R²` | Giống + `Max_Error`, `RMSLE` | `RMSLE` là chỉ số của cuộc thi |
| **K-Fold** | Chuẩn hóa toàn Train | Fit bộ biến đổi riêng từng fold | Chống rò rỉ chặt hơn |
| **Biểu đồ** | 18 | 18 (cùng tên tệp) | Lưu kép: `reports/figures/` và `reports/figures/<run_id>/` |
| **Điểm khởi chạy** | `python run_lab04.py` | `python run_lab04.py` | Giống |

## 2. Luồng thực thi 6 giai đoạn (`run_lab04.py`)

```text
[1. DATA LOADING]    src/data_loader.py
       │             Đọc data/raw/train.csv (1460 mẫu, 79 đặc trưng + SalePrice)
       ▼
[2. EDA]             src/eda.py
       │             Thống kê mô tả, tương quan, ngoại lai IQR/Z-Score, 4 biểu đồ EDA
       ▼
[3. PREPROCESSING]   src/preprocess.py
       │             Chia Train (1168) / Test (292) -> fit ColumnTransformer trên Train
       │             -> Train_sub (934) / Val (234) -> models/preprocessor.pkl
       ▼
[4. TRAINING]        src/train.py
       │             MLP (Train_sub, Val dừng sớm) + Linear/Tree/Forest (toàn Train); 4 biểu đồ huấn luyện
       ▼
[5. EVALUATION]      src/evaluate.py + src/model_summary.py
       │             Test (4 mô hình), Model Summary, 5-Fold CV, tuning 4 kiến trúc; 10 biểu đồ đánh giá
       ▼
[6. REPORTING]       src/report.py + render_report.py
                     docs/LAB_04_REPORT.md|html|pdf, reports/experiment_summary.md, 14 tiêu chí nghiệm thu tự kiểm tra
```

## 3. Trách nhiệm từng tệp
Xem `docs/FILE_GUIDE.md` (trích tự động từ docstring). Tóm tắt: `run_lab04.py` (khởi chạy), `config.yaml` (siêu tham số), `src/*` (12 module), `render_report.py` (HTML/PDF), `tests/test_lab04.py` (8 test), `notebooks/lab04.ipynb` (chạy lại từng nhiệm vụ).

## 4. Danh mục kiểm tra trước khi nộp
- [ ] `python run_lab04.py` chạy xong, bảng nghiệm thu 14/14 PASS.
- [ ] `pytest tests/test_lab04.py -v` → 8 passed.
- [ ] Đã điền tên/MSSV trong `docs/LAB_04_REPORT.md` và trả lời 5 câu hỏi phân tích (`docs/LAB_04_DESCRIPTION.md` mục 6).
- [ ] Đã đọc phần "Lưu ý trung thực" trong `README.md` và nêu các giới hạn trong báo cáo.
