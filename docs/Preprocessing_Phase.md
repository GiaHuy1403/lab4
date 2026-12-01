# Preprocessing Phase — Tiền xử lý chống Data Leakage (`docs/Preprocessing_Phase.md`)

## 1. Purpose — Mục đích

Giai đoạn tiền xử lý (`src/preprocess.py`) chia dữ liệu thành `Train` / `Validation` / `Test` và biến đổi đặc trưng (điền thiếu, chuẩn hóa, mã hóa one-hot) sao cho **mọi tham số của bộ biến đổi chỉ được học từ tập Train**. Đây là điều kiện bắt buộc để điểm số trên `Test` phản ánh đúng khả năng tổng quát hóa (tiêu chí `AC04`, `AC05`).

## 2. Input — Output

### Input

| Thành phần | Mô tả |
|---|---|
| `data/raw/train.csv` | `1460` bản ghi gốc |
| `config.yaml -> data, preprocessing` | `test_size = 0.2`, `validation_split = 0.2`, `random_state = 42`, `log_target = True`, `missing_drop_threshold = 0.4` |

### Output

| Thành phần | Mô tả |
|---|---|
| `models/preprocessor.pkl` | `ColumnTransformer` đã fit trên `1168` mẫu Train (dùng lại khi suy luận) |
| `data/processed/*.npy` | `X_train_scaled (1168, 301)`, `X_train_sub (934, 301)`, `X_val_scaled (234, 301)`, `X_test_scaled (292, 301)` và các vector `y_*` (thư mục này được `.gitignore` bỏ qua, sinh lại khi chạy) |
| `data/processed/scaler_statistics.json`, `preprocess_info.json`, `feature_names.json` | Trung bình/độ lệch chuẩn đã học, thông tin kiểm chứng rò rỉ, tên `301` đặc trưng |

## 3. How to do — Quy trình thực hiện

```text
 DataFrame gốc (1460)  --drop Id, SalePrice-->  X, y
      |  train_test_split(0.8/0.2, random_state=42)
      v
 Train (1168)                                   Test (292) -- khóa kín
      |  bỏ cột SỐ thiếu > 40% (đếm trên Train)       |
      |  ColumnTransformer.fit(Train)                       |  ColumnTransformer.transform(Test)
      |    số:        median -> StandardScaler              |
      |    phân loại: "None" -> OneHot(handle_unknown=ignore)
      |  y -> log1p(y)
      v
 train_test_split(Train, 0.8/0.2) -> Train_sub (934) + Validation (234)
```

**Các quyết định thiết kế:**

1. **Chia trước, fit sau:** `scaler.fit` chỉ thấy `1168` mẫu Train (`verify_no_data_leakage`).
2. **`NA` phân loại → `"None"`:** theo đặc tả Ames, đó là một mức có thông tin (không có hồ bơi/hàng rào/tầng hầm). Dùng `most_frequent` sẽ gán sai hàng loạt căn nhà.
3. **Ngưỡng thiếu chỉ áp cho cột số** và tính trên Train; số cột số bị loại: `0` (không cột số nào thiếu > 40%).
4. **`OneHotEncoder(handle_unknown="ignore")`:** một nhãn lạ ở Test hoặc ở fold khác không làm lỗi mà thành vector 0.
5. **Mục tiêu `log1p`:** giảm độ lệch từ `1.883` xuống `0.121`; đánh giá luôn đổi lại USD bằng `expm1`.
6. **K-Fold không rò rỉ:** `fit_transform_fold` fit bộ biến đổi riêng cho từng fold.

## 4. Evaluation metrics — Kết quả Thực nghiệm (Run `20261129_115432_0837b3`)

| Hạng mục | Giá trị |
|---|---|
| Train / Test | `1168` / `292` (80% / 20%) |
| Train_sub / Validation | `934` / `234` |
| `scaler_samples_seen` | `1168` (= `n_train`) |
| `leakage_free_verified` | `True` |
| Đặc trưng thô → sau mã hóa | `79` → `301` (`36` số + `265` cột one-hot) |
| Cột số bị loại | `0` |

Bằng chứng không rò rỉ được kiểm bởi `tests/test_lab04.py::test_02_anti_data_leakage`: trung bình `GrLivArea` mà scaler học bằng đúng trung bình của Train và **khác** trung bình của toàn bộ dữ liệu.

## 5. Used data — Dữ liệu sử dụng

| Tập dữ liệu | Số mẫu | Vai trò |
|---|---:|---|
| Train_sub | `934` | Cập nhật trọng số MLP; huấn luyện baseline dùng toàn bộ Train (`1168`) |
| Validation | `234` | Giám sát `EarlyStopping` |
| Test | `292` | Chỉ dùng ở bước đánh giá cuối |
