# Tests Phase — Kiểm thử Đơn vị Tự động (`docs/Tests_Phase.md`)

## 1. Purpose — Mục đích

Bộ kiểm thử `tests/test_lab04.py` gồm **8 unit test** chạy trên **dữ liệu thật** (`data/raw/train.csv`) để bảo vệ các chốt chặn chất lượng: toàn vẹn dữ liệu, chống rò rỉ, đúng đắn của MLP, Random Forest `sqrt`, chỉ số, OLS, Decision Tree và K-Fold/điều chuẩn (tiêu chí `AC13`).

## 2. Input — Output

### Input

| Thành phần | Mô tả |
|---|---|
| `data/raw/train.csv`, `config.yaml` | Dữ liệu và cấu hình thật |
| `src/*` | Mã nguồn được kiểm thử |

### Output

| Thành phần | Mô tả |
|---|---|
| Kết quả pytest/unittest | `pytest tests/test_lab04.py: 8 passed, 0 failed` (Run `20261129_115432_0837b3`) |

## 3. How to do — Quy trình thực hiện

```bash
pytest tests/test_lab04.py -v
# hoặc: python -m unittest tests.test_lab04 -v
```

Bước `REPORTING` của pipeline tự chạy bộ test này và ghi kết quả vào bảng nghiệm thu (`AC13`).

## 4. Evaluation metrics — Danh sách kiểm thử

| Test | Nội dung kiểm định |
|---|---|
| `test_01_dataset_integrity` | Kiểm định Ames Housing có đúng 1460 x 81, 36 đặc trưng số, 43 phân loại, 7829 ô thiếu, 0 trùng lặp. |
| `test_02_anti_data_leakage` | Kiểm định bộ chuẩn hóa chỉ fit trên Train (1168 mẫu), không nhìn thấy Test (292 mẫu). |
| `test_03_numpy_mlp_forward_and_param_count` | Kiểm định NumpyMLP (13 -> 8 -> 4 -> 1): đúng số tham số, loss giảm, Dropout tắt khi predict. |
| `test_04_random_forest_sqrt_max_features` | Kiểm định Random Forest lấy đúng int(sqrt(n_features)) đặc trưng mỗi lần chia (max_features='sqrt'). |
| `test_05_metrics_and_residual_diagnostics` | Kiểm định chỉ số hồi quy (MSE, RMSE, MAE, MAPE, R2, Max_Error) và chẩn đoán phần dư (LL, AIC, BIC, DW). |
| `test_06_linear_regression_matches_least_squares` | Kiểm định Linear Regression khớp nghiệm OLS giải bằng np.linalg.lstsq (có intercept). |
| `test_07_decision_tree` | Kiểm định Decision Tree: độ sâu <= max_depth và dự đoán nằm trong miền giá trị của y_train. |
| `test_08_tuning_kfold_and_regularization` | Kiểm định K-Fold không rò rỉ theo fold, phủ mẫu đúng một lần, và L2 làm giảm chuẩn trọng số MLP. |

Ngoài các assert trên, test 02 kiểm chứng chống rò rỉ bằng chứng cứ số học: trung bình `GrLivArea` của scaler khớp trung bình Train và **khác** trung bình toàn bộ dữ liệu.

## 5. Used data — Dữ liệu sử dụng

| Dữ liệu | Ghi chú |
|---|---|
| `data/raw/train.csv` (1460 × 81) | Test 01, 02, 04, 06, 07, 08 |
| Dữ liệu tổng hợp tạo ngay trong test (`RandomState` cố định) | Test 03 (MLP 13→8→4→1), 05 (chỉ số, chẩn đoán), 06 (OLS) |
