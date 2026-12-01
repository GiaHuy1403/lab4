# FILE GUIDE — Hướng dẫn Đọc Mã nguồn & Tệp Dự án (`docs/FILE_GUIDE.md`)

Tài liệu này giúp người đọc tìm nhanh từng tệp trong dự án, vai trò của nó và các hàm chính. Danh sách hàm được **trích tự động từ docstring 5W1H** của mã nguồn (`What:`), nên luôn khớp với code.

## 1. Luồng dữ liệu tổng quát

```text
data/raw/train.csv
   -> data_loader  (kiểm toán)         -> eda (CSV/JSON + 4 biểu đồ)
   -> preprocess   (chia, fit trên Train, one-hot) -> models/preprocessor.pkl
   -> train        (MLP + 3 baseline)  -> models/*, mlp_training_history.*, 4 biểu đồ
   -> evaluate     (Train/Test) + model_summary (CV, tuning, summary) -> reports/metrics/*, predictions/*, 10 biểu đồ
   -> report + render_report -> docs/LAB_04_REPORT.md|html|pdf
```

## 2. Tệp ở thư mục gốc

| Tệp | Vai trò |
|---|---|
| `run_lab04.py` | Điểm khởi chạy duy nhất: `python run_lab04.py` |
| `render_report.py` | Dựng HTML tự chứa (ảnh Base64) và PDF; chạy độc lập được: `python render_report.py` |
| `config.yaml` | Siêu tham số tập trung (dữ liệu, tiền xử lý, MLP, baseline, tuning/CV) |
| `requirements.txt` | Thư viện cần cài |

## 3. Mã nguồn `src/`

### `src/utils.py` — Cấu hình, đường dẫn, seed, đọc/ghi JSON & CSV UTF-8-BOM (152 dòng)

| Thành phần | Nhiệm vụ (What) |
|---|---|
| `load_config()` | Đọc tệp cấu hình YAML trung tâm. |
| `ensure_dir()` | Tạo thư mục (và thư mục cha) nếu chưa tồn tại. |
| `resolve()` | Đổi đường dẫn tương đối trong config thành đường dẫn tuyệt đối từ ROOT_DIR. |
| `make_run_id()` | Sinh mã phiên chạy dạng YYYYMMDD_HHMMSS_xxxxxx. |
| `now_iso()` | Thời điểm hiện tại dạng ISO-8601. Why: Ghi metadata. Input: Không. Output: str. How: datetime.now().astimezone().isoformat. |
| `set_global_seeds()` | Cố định hạt giống ngẫu nhiên cho random, numpy và (tùy chọn) torch. |
| `save_json()` | Ghi đối tượng ra tệp JSON (utf-8, indent=4). |
| `load_json()` | Đọc tệp JSON. |
| `save_csv()` | Ghi DataFrame ra CSV UTF-8 có BOM. |
| `configure_console_utf8()` | Ép stdout/stderr dùng UTF-8. |

### `src/tracking.py` — Run_ID, nhật ký `.log`, tiến độ `.json`, lịch sử thực nghiệm `.csv` (101 dòng)

| Thành phần | Nhiệm vụ (What) |
|---|---|
| `create_run()` | Tạo phiên chạy mới và tệp tiến độ progress_<run_id>.json. |
| `write_log()` | Ghi một dòng nhật ký vào logs/pipeline_<run_id>.log. |
| `update_progress()` | Cập nhật trạng thái một bước trong progress_<run_id>.json. |
| `finish_run()` | Đóng phiên chạy (chỉ gọi đúng 1 lần). |
| `append_experiment_log()` | Thêm một dòng vào lịch sử thực nghiệm (reports/metrics/experiment_history.csv và docs/experiment_logs.csv). |

### `src/data_loader.py` — Đọc `train.csv`, kiểm toán dữ liệu (73 dòng)

| Thành phần | Nhiệm vụ (What) |
|---|---|
| `load_housing_dataframe()` | Đọc trực tiếp data/raw/train.csv (Kaggle House Prices — Ames). |
| `inspect_dataset()` | Kiểm toán toàn vẹn dữ liệu: kích thước, thiếu, trùng lặp, kiểu cột. |
| `main()` | Bước 1 của pipeline — nạp dữ liệu và in báo cáo kiểm toán. |

### `src/eda.py` — Thống kê mô tả, tương quan, ngoại lai, biểu đồ EDA (58 dòng)

| Thành phần | Nhiệm vụ (What) |
|---|---|
| `outlier_audit()` | Kiểm toán ngoại lai theo IQR (1.5x) và |Z| > 3 cho các cột số. |
| `main()` | Bước EDA của pipeline. |

### `src/preprocess.py` — Chia tập, ColumnTransformer, chống rò rỉ, biến đổi theo fold (146 dòng)

| Thành phần | Nhiệm vụ (What) |
|---|---|
| `build_preprocessor()` | Tạo ColumnTransformer: số -> median + StandardScaler; phân loại -> điền "None" + One-Hot. |
| `verify_no_data_leakage()` | Xác minh bộ chuẩn hóa chỉ "nhìn thấy" các mẫu Train. |
| `prepare_splits()` | Chia Train/Test 80/20, fit preprocessor trên Train, tách Validation 20% của Train. |
| `fit_transform_fold()` | Fit bộ biến đổi chỉ trên phần Train của một fold rồi transform phần Validation của fold đó. |
| `inverse_target()` | Đưa dự đoán từ thang mô hình (log1p) về USD. |
| `main()` | Bước tiền xử lý của pipeline — lưu preprocessor, các tập đã chuẩn hóa và siêu dữ liệu. |

### `src/model.py` — MLP (NumPy/PyTorch) và 3 mô hình đối chiếu (377 dòng)

| Thành phần | Nhiệm vụ (What) |
|---|---|
| `torch_available()` | Kiểm tra PyTorch có import được an toàn không. |
| `resolve_backend()` | Chọn backend MLP theo config.mlp_model.backend ("auto" | "torch" | "numpy"). |
| `get_backend_info()` | Trả thông tin backend để ghi vào log/metadata/báo cáo. |
| `class _BaseMLP` |  |
| `class NumpyMLP` | MLP viết thuần NumPy: ReLU, Dropout (inverted), MSE, Adam, L2. |
| `class TorchMLP` | MLP PyTorch (nn.Sequential) cùng giao diện với NumpyMLP. |
| `build_mlp()` | Tạo MLP theo backend đã chọn. |
| `mlp_file_name()` | Tên tệp lưu MLP theo backend. Why: .pt vs .npz. Input: config. Output: str. How: resolve_backend. |
| `load_mlp()` | Nạp MLP đã lưu. Why: Evaluate/Inference. Input: config. Output: MLP. How: chọn lớp theo backend. |
| `build_baselines()` | Tạo Linear Regression, Decision Tree, Random Forest từ config. |

### `src/train.py` — Huấn luyện MLP + 3 baseline, lưu mô hình và lịch sử (91 dòng)

| Thành phần | Nhiệm vụ (What) |
|---|---|
| `train_mlp()` | Huấn luyện MLP (Adam + MSE + L2 + Dropout) và giám sát Validation với EarlyStopping. |
| `architecture_description()` | Mô tả kiến trúc MLP đã huấn luyện (các tầng, optimizer, điều chuẩn). |
| `main()` | Bước huấn luyện của pipeline: MLP + 3 baseline trên Train. |

### `src/evaluate.py` — Chỉ số Train/Test, dự đoán, suy luận, điều phối Model Summary & biểu đồ (151 dòng)

| Thành phần | Nhiệm vụ (What) |
|---|---|
| `compute_regression_metrics()` | Tính MSE, RMSE, MAE, MAPE (%), R², Max Error (USD) và RMSLE (chỉ số chính của cuộc thi Kaggle). |
| `load_trained_models()` | Nạp 4 mô hình đã huấn luyện từ models/. |
| `predict_house_price()` | Suy luận giá nhà (USD) từ dữ liệu THÔ (chưa chuẩn hóa) của một hoặc nhiều căn nhà. |
| `main()` | Bước đánh giá của pipeline (Train/Test + Model Summary + K-Fold + Tuning + biểu đồ). |

### `src/model_summary.py` — Model Summary kiểu statsmodels, 5-Fold CV, tuning kiến trúc (348 dòng)

| Thành phần | Nhiệm vụ (What) |
|---|---|
| `compute_residual_diagnostics()` | Tính Log-Likelihood, AIC, BIC, HQIC, Durbin-Watson, Ljung-Box (lag 1), Jarque-Bera, Heteroskedasticity, F-statistic. |
| `build_baseline_text()` | Dựng summary cho Linear Regression / Decision Tree / Random Forest (thông tin tham số/cấu trúc thực tế). |
| `run_kfold_and_architecture_tuning()` | 5-Fold CV cho 4 mô hình + 3 biến thể MLP và Tuning 4 kiến trúc — chỉ trên tập Train. |
| `main()` | Sinh Model Summary (CSV/TXT/JSON + docs/Model_Summary.md), 5-Fold CV và Tuning kiến trúc. |

### `src/visualize.py` — 18 biểu đồ lưu kép (reports/figures/ và theo run_id) (204 dòng)

| Thành phần | Nhiệm vụ (What) |
|---|---|
| `create_stage_figure_dir()` | Tạo thư mục lịch sử reports/figures/<run_id>/<stage>/. |
| `plot_eda_figures()` | Vẽ 4 biểu đồ EDA: phân phối giá, heatmap tương quan, phân phối đặc trưng, quan hệ đặc trưng–giá. |
| `plot_training_figures()` | Vẽ 4 biểu đồ huấn luyện: chia tập, đường cong loss/MAE, Train vs Validation, thời gian huấn luyện. |
| `plot_evaluation_figures()` | Vẽ 10 biểu đồ đánh giá: Actual vs Predicted, phần dư, so sánh MSE/MAE/MAPE/R², K-Fold CV, tuning kiến trúc. |

### `src/report.py` — Báo cáo Markdown, bảng nghiệm thu, gọi render_report (270 dòng)

| Thành phần | Nhiệm vụ (What) |
|---|---|
| `md_table()` | DataFrame -> bảng Markdown. Why: không phụ thuộc tabulate. Input: df, cols. Output: str. How: nối chuỗi, số lớn không lẻ thập phân. |
| `run_pytest()` | Chạy pytest tests/test_lab04.py và đọc kết quả. |
| `acceptance()` | Tự kiểm 14 tiêu chí nghiệm thu AC01–AC14 từ tệp thực tế. |
| `conclusions()` | Sinh các nhận xét/kết luận từ số liệu (không viết cứng). |
| `build_markdown()` | Dựng nội dung báo cáo Markdown 8 mục theo bố cục dự án mẫu. |
| `main()` | Bước Reporting: ghi LAB_04_REPORT.md, experiment_summary.md, report_<run_id>.md, rồi HTML/PDF. |

### `src/pipeline.py` — Điều phối 6 bước, ghi tiến độ/nhật ký (59 dòng)

| Thành phần | Nhiệm vụ (What) |
|---|---|
| `run_pipeline()` | Chạy tuần tự Data -> EDA -> Preprocess -> Train -> Evaluate (+Model Summary) -> Report bằng 1 lệnh. |
| `main()` | CLI argparse. Why: python run_lab04.py [--skip-eda] [--skip-train]. Input: sys.argv. Output: None. How: gọi run_pipeline. |

## 4. Kiểm thử và notebook

| Tệp | Vai trò |
|---|---|
| `tests/test_lab04.py` | 8 unit test trên dữ liệu thật (xem `docs/Tests_Phase.md`) |
| `notebooks/lab04.ipynb` | Notebook 36 ô, chạy lại từng nhiệm vụ của đề bằng hàm trong `src/`, đã thực thi sẵn |

## 5. Thư mục dữ liệu và kết quả

| Thư mục | Nội dung |
|---|---|
| `data/raw/` | `train.csv` (Kaggle House Prices) |
| `data/processed/` | Mảng `.npy`, `scaler_statistics.json`... (sinh khi chạy, `.gitignore` bỏ qua) |
| `models/` | `preprocessor.pkl`, `mlp_regression.npz`, `linear_regression.pkl`, `decision_tree.pkl`, `random_forest.pkl`, lịch sử huấn luyện, `training_metadata.json` |
| `reports/metrics/` | Toàn bộ CSV/JSON/TXT chỉ số |
| `reports/figures/` | 18 biểu đồ (+ thư mục theo `run_id`) |
| `reports/predictions/` | Dự đoán từng mẫu Test |
| `logs/`, `progress_results/` | Nhật ký và tiến độ từng phiên chạy |
| `docs/` | Tài liệu theo giai đoạn/mô hình, báo cáo, `experiment_logs.csv` |
