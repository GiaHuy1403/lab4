# EDA Phase — Phân tích Khám phá Dữ liệu (`docs/Eda_Phase.md`)

## 1. Purpose — Mục đích

Giai đoạn **Exploratory Data Analysis (EDA)** (`src/data_loader.py` và `src/eda.py`) kiểm tra tính toàn vẹn của bộ dữ liệu **Ames Housing**, khảo sát phân phối của biến mục tiêu `SalePrice`, đo mức tương quan tuyến tính Pearson giữa 36 đặc trưng số với giá nhà và **kiểm toán ngoại lai (Outlier Audit)** bằng cả **IQR** lẫn **Z-Score (`|z| > 3`)** mà vẫn bảo toàn nguyên vẹn toàn bộ `1460` bản ghi gốc.

## 2. Input — Output

### Input

| Thành phần | Mô tả |
|---|---|
| `data/raw/train.csv` | Tệp dữ liệu gốc Kaggle House Prices (`1460` bản ghi × `81` cột: `Id`, `79` đặc trưng, `SalePrice`) |
| `config.yaml -> data, paths` | Tên biến mục tiêu (`SalePrice`), cột `Id`, ngưỡng thiếu `0.4` và đường dẫn lưu báo cáo |

### Output

| Thành phần | Mô tả |
|---|---|
| `reports/metrics/eda_descriptive_statistics.csv` | Thống kê mô tả các biến số (`count`, `mean`, `std`, `min`, `50%`, `max`, `skewness`) |
| `reports/metrics/eda_correlation_matrix.csv` | Ma trận tương quan Pearson các biến số (gồm `SalePrice`) |
| `reports/metrics/eda_outlier_analysis.csv` | Kiểm toán ngoại lai theo `IQR` (`[Q1 - 1.5·IQR, Q3 + 1.5·IQR]`) và `|Z-Score| > 3` |
| `reports/metrics/eda_summary.json` | Tóm tắt: kích thước, thiếu dữ liệu, độ lệch, tương quan với mục tiêu |
| `reports/figures/target_distribution.png` | Phân phối `SalePrice` và `log1p(SalePrice)` (Histogram + KDE + Boxplot) |
| `reports/figures/correlation_heatmap.png` | Ma trận tương quan top-14 đặc trưng số |
| `reports/figures/feature_distributions.png` | Phân phối 6 đặc trưng tương quan mạnh nhất |
| `reports/figures/feature_target_relationships.png` | Phân tán đặc trưng – giá nhà kèm đường hồi quy |

## 3. How to do — Quy trình thực hiện

```text
  data/raw/train.csv (1460 x 81)
                    |
                    v
    [1] Integrity Check (src/data_loader.py):
        7,829 ô thiếu / 19 cột | 0 dòng trùng lặp
                    |
                    v
    [2] Descriptive Stats & Skewness (src/eda.py)
                    |
                    v
    [3] Pearson Correlation (đặc trưng số vs SalePrice)
                    |
                    v
    [4] Outlier Audit (IQR & |Z-Score| > 3) -> giữ nguyên 1460 dòng (không xóa)
                    |
                    v
    Save CSV/JSON (reports/metrics/) & 4 PNG (reports/figures/ + reports/figures/<run_id>/eda/)
```

**Lưu ý đặc thù của Ames:** `NA` trong cột phân loại (`PoolQC`, `Fence`, `Alley`, `GarageType`, `BsmtQual`...) nghĩa là *"không có"* theo `data_description.txt` của bộ dữ liệu, không phải thiếu ngẫu nhiên. Vì vậy `pandas` đọc chúng là `NaN` nhưng bước tiền xử lý mã hóa lại thành mức `"None"`.

## 4. Evaluation metrics — Chỉ số & Kết quả Thực nghiệm (Run `20261129_115432_0837b3`)

- **Kiểm tra toàn vẹn:** `1460` mẫu × `81` cột, `7,829` ô thiếu, `0` dòng trùng lặp, `36` đặc trưng số + `43` đặc trưng phân loại.
- **Cột thiếu nhiều nhất:** `PoolQC` (1453 dòng, 99.5%), `MiscFeature` (1406 dòng, 96.3%), `Alley` (1369 dòng, 93.8%), `Fence` (1179 dòng, 80.8%), `MasVnrType` (872 dòng, 59.7%), `FireplaceQu` (690 dòng, 47.3%), `LotFrontage` (259 dòng, 17.7%), `GarageType` (81 dòng, 5.5%).
- **Thống kê `SalePrice`:** Mean = `$180,921`, Std = `$79,443`, Median = `$163,000`, Min = `$34,900` (> 0, đảm bảo `MAPE` không chia cho 0), Max = `$755,000`.
- **Độ lệch:** `skew(SalePrice) = 1.883` (lệch phải mạnh) → `skew(log1p(SalePrice)) = 0.121` (gần đối xứng). Đây là lý do mô hình được huấn luyện trên thang `log1p`.
- **Tương quan Pearson mạnh nhất với `SalePrice`:** `OverallQual` ($r = +0.7910$), `GrLivArea` ($r = +0.7086$), `GarageCars` ($r = +0.6404$), `GarageArea` ($r = +0.6234$), `TotalBsmtSF` ($r = +0.6136$), `1stFlrSF` ($r = +0.6059$).
- **Kiểm toán ngoại lai (`eda_outlier_analysis.csv`)**, 6 biến có tỷ lệ ngoại lai IQR cao nhất:

| Feature | IQR_Outlier_Count | IQR_Outlier_Pct | ZScore_gt3_Count |
| :--- | ---: | ---: | ---: |
| EnclosedPorch | 208 | 14.2500 | 51 |
| BsmtFinSF2 | 167 | 11.4400 | 50 |
| OverallCond | 125 | 8.5600 | 28 |
| ScreenPorch | 116 | 7.9500 | 55 |
| LotFrontage | 88 | 7.3300 | 12 |
| MSSubClass | 103 | 7.0500 | 30 |

- **Ngoại lai nổi tiếng của Ames:** có `4` dòng `GrLivArea > 4000 ft²`: (Id 524: 4,676 ft², $184,750), (Id 692: 4,316 ft², $755,000), (Id 1183: 4,476 ft², $745,000), (Id 1299: 5,642 ft², $160,000). Trong đó **Id 524 và Id 1299** có diện tích rất lớn nhưng giá thấp bất thường (ngoại lai thật); hai căn còn lại (Id 692 và Id 1183) có giá cao tương xứng diện tích. Cả bốn dòng đều **được giữ nguyên** theo quy tắc kiểm toán; hai ngoại lai thật là nguyên nhân làm R² thang USD của 5-Fold CV dao động (xem `Evaluation_Phase.md`).

## 5. Used data — Dữ liệu sử dụng

| Tập dữ liệu | Số mẫu | Số cột | Ghi chú |
|---|---:|---:|---|
| `data/raw/train.csv` | `1460` | `81` | Toàn bộ dữ liệu thô, giữ nguyên `100%` số dòng; `Id` không dùng làm đặc trưng |
