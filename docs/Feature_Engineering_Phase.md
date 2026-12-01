# Feature Engineering Phase — Biểu diễn Đặc trưng & Không gian Ẩn (`docs/Feature_Engineering_Phase.md`)

## 1. Purpose — Mục đích

Giai đoạn này mô tả cách dữ liệu thô `79` đặc trưng được biểu diễn thành `301` đặc trưng số cho mô hình, và **đánh giá mức quan trọng của đặc trưng** theo từng mô hình (Random Forest, Decision Tree, Linear Regression) cũng như **không gian ẩn** mà MLP học được. Bài này **không** tạo đặc trưng thủ công mới (ví dụ `TotalSF`, tuổi nhà); đó là hướng mở rộng được nêu ở mục 4.

## 2. Input — Output

### Input

| Thành phần | Mô tả |
|---|---|
| `models/preprocessor.pkl`, `data/processed/feature_names.json` | Bộ biến đổi và tên `301` đặc trưng sau mã hóa |
| `models/random_forest.pkl`, `decision_tree.pkl`, `linear_regression.pkl`, `mlp_regression.npz` | Mô hình đã huấn luyện |

### Output

| Thành phần | Mô tả |
|---|---|
| Bảng độ quan trọng (mục 4) | Trích từ thuộc tính `feature_importances_`, `coef_` và trọng số MLP |
| `docs/Model_Summary.md` | Top 12 đặc trưng theo từng mô hình trong bố cục statsmodels |

## 3. How to do — Quy trình thực hiện

```text
 raw (79 cột)  -> ColumnTransformer ->  36 cột số (median + StandardScaler)
                                    ->  265 cột one-hot (NA -> "None")
                                    =   301 đặc trưng đầu vào của mô hình
 MLP: 301 -> 128 -> 64 -> 32 (không gian ẩn cuối) -> 1
```

Cách tái lập phân tích không gian ẩn (đoạn mã dùng để sinh số liệu mục 4):

```python
a = s["X_test_scaled"]
for W, b in model.weights()[:-1]:
    a = np.maximum(a @ W + b, 0)            # kích hoạt tầng ẩn cuối (292 x 32)
Ac = a - a.mean(0); U, S, Vt = np.linalg.svd(Ac, full_matrices=False)
evr = S**2 / (S**2).sum(); pc1 = Ac @ Vt[0]
```

## 4. Evaluation metrics — Kết quả (Run `20261129_115432_0837b3`)

### 4.1. Random Forest — 10 đặc trưng quan trọng nhất (trung bình giảm tạp chất)

| Đặc trưng | Importance |
|---|---:|
| `OverallQual` | 0.0825 |
| `GrLivArea` | 0.0669 |
| `GarageCars` | 0.0477 |
| `TotalBsmtSF` | 0.0455 |
| `GarageYrBlt` | 0.0385 |
| `YearBuilt` | 0.0385 |
| `GarageArea` | 0.0344 |
| `FullBath` | 0.0318 |
| `1stFlrSF` | 0.0306 |
| `YearRemodAdd` | 0.0287 |

Gộp các cột one-hot về đặc trưng gốc, 6 đặc trưng đứng đầu: `OverallQual` (0.0825), `GrLivArea` (0.0669), `ExterQual` (0.0484), `GarageCars` (0.0477), `TotalBsmtSF` (0.0455), `GarageYrBlt` (0.0385).

### 4.2. Decision Tree — 10 đặc trưng quan trọng nhất

| Đặc trưng | Importance |
|---|---:|
| `OverallQual` | 0.6218 |
| `GrLivArea` | 0.1327 |
| `TotalBsmtSF` | 0.0809 |
| `GarageCars` | 0.0319 |
| `BsmtFinSF1` | 0.0192 |
| `CentralAir_Y` | 0.0180 |
| `OverallCond` | 0.0154 |
| `GarageType_Detchd` | 0.0107 |
| `GarageArea` | 0.0070 |
| `BsmtUnfSF` | 0.0068 |

Cây nông (`max_depth = 6`) dồn `62.2%` độ quan trọng vào `OverallQual`.

### 4.3. Linear Regression — 10 hệ số lớn nhất theo `|coef|`

| Đặc trưng | Hệ số (thang log1p) |
|---|---:|
| `PoolQC_None` | +1.9587 |
| `RoofMatl_ClyTile` | -1.5187 |
| `PoolQC_Gd` | -0.9770 |
| `Condition2_PosN` | -0.7683 |
| `PoolQC_Fa` | -0.6954 |
| `RoofMatl_Metal` | +0.3467 |
| `Condition2_Feedr` | +0.3447 |
| `Condition2_RRAe` | -0.3255 |
| `Condition2_PosA` | +0.3243 |
| `Functional_Sev` | -0.3145 |

> **Cảnh báo diễn giải:** các cột one-hot của cùng một biến cộng lại bằng 1 nên đa cộng tuyến hoàn hảo với intercept; nghiệm bình phương tối thiểu chọn nghiệm chuẩn nhỏ nhất, dồn hệ số lớn vào các mức hiếm (ví dụ `PoolQC_None`, `RoofMatl_ClyTile`). Hệ số này **không** có nghĩa "đặc trưng quan trọng"; hãy dùng bảng 4.1 để đọc độ quan trọng.

### 4.4. Không gian ẩn của MLP (tầng ẩn cuối: 32 nơ-ron, trên tập Test)

- Thành phần chính thứ nhất (PC1) giải thích **79.8%** phương sai, PC1+PC2 giải thích **98.5%**.
- Tương quan Pearson giữa PC1 và `log1p(SalePrice)` thực tế: **+0.9451** — mạng nén `301` đặc trưng thành một trục gần như "mức giá".
- Số nơ-ron ReLU "chết" (không kích hoạt với mọi mẫu Test): **3/32**.

## 5. Used data — Dữ liệu sử dụng

| Tập dữ liệu | Số mẫu | Ghi chú |
|---|---:|---|
| Train (`X_train_scaled`) | `1168` | Nơi học độ quan trọng (cây/rừng/hồi quy) |
| Test (`X_test_scaled`) | `292` | Chỉ dùng để quan sát kích hoạt tầng ẩn (không cập nhật tham số nào) |
