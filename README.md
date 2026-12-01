# Lab04 — MLP Regression: Dự đoán giá nhà Ames (House Prices)

Bài thực hành 4 môn Học máy (Chương 5 — Artificial Neural Networks), **cùng khung kiến trúc và hệ thống tài liệu với `Lab04_ML-main`** (Boston Housing) nhưng dùng bộ dữ liệu **Ames Housing** của Kaggle *House Prices — Advanced Regression Techniques* (1460 × 81).

> **Trước khi nộp:** điền tên và MSSV ở đầu `docs/LAB_04_REPORT.md` (mục "Sinh viên thực hiện"), rồi chạy lại `python run_lab04.py` nếu muốn báo cáo HTML/PDF có thông tin đó.

## 1. Chạy nhanh

```bash
pip install -r requirements.txt
python run_lab04.py                    # 6 bước, ~1–2 phút
pytest tests/test_lab04.py -v          # 8 unit test
jupyter notebook notebooks/lab04.ipynb # chạy lại từng nhiệm vụ của đề
```

Dữ liệu `data/raw/train.csv` đã kèm sẵn. Chi tiết: [`docs/EXECUTION_GUIDE.md`](docs/EXECUTION_GUIDE.md).

## 2. Pipeline

`DATA_LOADING → EDA → PREPROCESSING (chống rò rỉ) → TRAINING (MLP + 3 baseline) → EVALUATION (Test, Model Summary, 5-Fold CV, tuning) → REPORTING (MD/HTML/PDF)`

## 3. Kết quả chính (Run `20261129_115432_0837b3`, tập Test 292 mẫu)

| Model | RMSE | MAE | MAPE | R2 | RMSLE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MLP Regression | 26,595 | 15,563 | 9.0798 | 0.9078 | 0.1312 |
| Linear Regression | 22,902 | 15,076 | 9.2191 | 0.9316 | 0.1321 |
| Decision Tree | 45,306 | 27,102 | 15.6054 | 0.7324 | 0.2077 |
| Random Forest | 38,179 | 20,047 | 11.7208 | 0.8100 | 0.1705 |

5-Fold CV (Train):

| Model | CV_R2_Mean | CV_R2_Std | CV_RMSLE_Mean | CV_RMSLE_Std |
| :--- | ---: | ---: | ---: | ---: |
| Random Forest | 0.8049 | 0.0203 | 0.1539 | 0.0148 |
| MLP Regression | 0.7518 | 0.1719 | 0.1386 | 0.0258 |
| Decision Tree | 0.6977 | 0.0537 | 0.2032 | 0.0206 |
| Linear Regression | 0.3514 | 0.8194 | 0.1659 | 0.0254 |

- MLP (`301 → 128 → 64 → 32 → 1`, `49,025` tham số) đứng đầu RMSLE và MAPE trên Test và đứng đầu RMSLE trong CV; trên Test chênh lệch với Linear Regression rất nhỏ (RMSLE `0.0009`), còn Linear Regression cao nhất về R².
- R² thang USD trong CV của Linear/MLP dao động mạnh do hai ngoại lai thật `Id 524`, `Id 1299` (`GrLivArea` 4.676 và 5.642 ft², giá thấp); Random Forest ổn định nhất. Xem `docs/Evaluation_Phase.md`.
- Hai lần chạy liên tiếp (`20261129_115252_237862`, `20261129_115432_0837b3`) cho kết quả giống hệt nhau (seed 42).

## 4. Tài liệu

| Tài liệu | Nội dung |
| :--- | :--- |
| [`docs/LAB_04_DESCRIPTION.md`](docs/LAB_04_DESCRIPTION.md) | Đề bài, khác biệt so với Boston, 14 tiêu chí nghiệm thu, câu hỏi phân tích |
| [`docs/LAB_04_REPORT.md`](docs/LAB_04_REPORT.md) / `.html` / `.pdf` | Báo cáo kết quả chạy thật (tự sinh) |
| `docs/Eda_Phase.md`, `Preprocessing_Phase.md`, `Feature_Engineering_Phase.md`, `Training_Phase.md`, `Evaluation_Phase.md`, `Inference_Phase.md`, `Tests_Phase.md` | Tài liệu 5 mục (Purpose, Input–Output, How to do, Evaluation metrics, Used data) cho từng giai đoạn |
| `docs/MLP Regression.md`, `LinearRegression.md`, `DecisionTreeRegression.md`, `RandomForestRegression.md` | Tài liệu từng mô hình |
| [`docs/Model_Comparison.md`](docs/Model_Comparison.md), [`docs/Model_Summary.md`](docs/Model_Summary.md) | So sánh 4 mô hình; thống kê chi tiết kiểu statsmodels |
| [`docs/FILE_GUIDE.md`](docs/FILE_GUIDE.md) | Hướng dẫn đọc mã nguồn (trích từ docstring) |
| [`agents/`](agents/) | `LAB.md` (đề), `RULES.md` (quy tắc), `StepByStep.md` (quy trình & ánh xạ) |

## 5. Lưu ý trung thực

- MLP trong kết quả kèm theo chạy bằng **backend NumPy tự cài** (`NumpyMLP`); nhánh PyTorch (`TorchMLP`) có sẵn nhưng chưa được kiểm chứng trong môi trường tạo bài.
- Test chỉ có 292 mẫu: chênh lệch nhỏ giữa các mô hình nằm trong nhiễu lấy mẫu.
- Chưa tinh chỉnh siêu tham số cây/rừng, chưa thử feature engineering hay loại ngoại lai.
- Dữ liệu: De Cock (2011), *Ames, Iowa: Alternative to the Boston Housing Data*; bản Kaggle *House Prices — Advanced Regression Techniques*.
