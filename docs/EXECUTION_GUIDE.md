# EXECUTION GUIDE — Hướng dẫn Thực thi Lab04 (`docs/EXECUTION_GUIDE.md`)

## 1. Chuẩn bị môi trường

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`wkhtmltopdf` (tùy chọn) dùng để xuất PDF; nếu thiếu, pipeline vẫn sinh HTML và bỏ qua PDF (có thể mở HTML rồi chọn *In / Lưu PDF*).

## 2. Dữ liệu

`data/raw/train.csv` đã kèm sẵn (`1460` × `81`). Nếu thiếu, tải từ https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data (hoặc `kaggle competitions download -c house-prices-advanced-regression-techniques`) rồi đặt vào `data/raw/train.csv`.

## 3. Chạy toàn bộ pipeline

```bash
python run_lab04.py                  # ~1–2 phút trên CPU
python run_lab04.py --skip-eda       # bỏ qua bước EDA
python run_lab04.py --skip-train     # dùng lại mô hình đã lưu
```

Pipeline có 6 bước: `DATA_LOADING → EDA → PREPROCESSING → TRAINING → EVALUATION (+Model Summary, 5-Fold CV, tuning) → REPORTING`. Mỗi lần chạy sinh một `Run_ID` mới (`logs/pipeline_<run_id>.log`, `progress_results/progress_<run_id>.json`, `reports/figures/<run_id>/`).

## 4. Chạy từng bước / Notebook / Test

```bash
python -m src.data_loader && python -m src.eda && python -m src.preprocess
python -m src.train && python -m src.evaluate
python render_report.py              # chỉ dựng lại HTML/PDF từ kết quả mới nhất
jupyter notebook notebooks/lab04.ipynb
pytest tests/test_lab04.py -v
```

## 5. Backend MLP

`config.yaml -> mlp_model.backend`: `auto` (PyTorch nếu import được, ngược lại NumPy), `torch` hoặc `numpy`. Bản đã kèm kết quả được chạy bằng **NumPy** (`NumPy (NumpyMLP — tự cài Backprop/Adam)`); nhánh PyTorch có sẵn nhưng chưa được kiểm chứng trong môi trường tạo bài. Hai backend dùng cùng siêu tham số và giao diện nhưng khác bộ sinh số ngẫu nhiên nên kết quả có thể chênh nhẹ.

## 6. Kết quả sinh ra

`models/`, `reports/metrics/*.csv|json|txt`, `reports/figures/*.png`, `reports/predictions/*.csv`, `reports/LAB_04_REPORT.html|pdf`, `docs/LAB_04_REPORT.md|html|pdf`, `docs/Model_Summary.md`, `docs/experiment_logs.csv`.

## 7. Lỗi thường gặp

| Triệu chứng | Cách xử lý |
|---|---|
| `FileNotFoundError: data/raw/train.csv` | Tải dữ liệu theo mục 2 |
| Crash khi `import torch` | Đặt `backend: "numpy"` trong `config.yaml` |
| Không có PDF | Cài `wkhtmltopdf` hoặc in từ HTML |
| Kết quả khác bản đã kèm | Khác backend (PyTorch vs NumPy) hoặc phiên bản thư viện |
