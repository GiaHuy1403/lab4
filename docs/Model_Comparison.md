# Model Comparison — So sánh 4 Mô hình Hồi quy (`docs/Model_Comparison.md`)

## 1. Purpose — Mục đích

Tổng hợp và so sánh **MLP Regression**, **Linear Regression**, **Decision Tree** và **Random Forest** trên cùng tập Train/Test, cùng seed và cùng quy trình tiền xử lý (Task 6 của đề `Practice exercise 4`), kết hợp 5-Fold CV để tránh phụ thuộc vào một lần chia Test duy nhất.

## 2. Input — Output

### Input

| Thành phần | Mô tả |
|---|---|
| `reports/metrics/test_metrics_comparison.csv`, `metrics_summary.csv` | Chỉ số Test/Train |
| `reports/metrics/kfold_cross_validation.csv`, `kfold_error_analysis.csv` | 5-Fold CV |
| `reports/figures/model_comparison_{mse,mae,mape,r2}.png`, `actual_vs_predicted_all.png`, `kfold_cv_comparison.png` | Biểu đồ so sánh |

### Output

Tài liệu này (không sinh thêm tệp dữ liệu).

## 3. How to do — Quy trình thực hiện

1. Dùng chung `prepare_splits` (cùng `Train 1168` / `Test 292`, `random_state = 42`).
2. Huấn luyện MLP trên Train_sub + Validation; 3 baseline trên toàn bộ Train.
3. Đổi dự đoán từ `log1p` về USD rồi tính 6 chỉ số (+ RMSLE) cho cả Train và Test.
4. Lặp lại trên 5 fold của Train (bộ biến đổi fit riêng từng fold).
5. Xếp hạng từng chỉ số và tổng hợp hạng trung bình.

## 4. Evaluation metrics — Kết quả (Run `20261129_115432_0837b3`)

### 4.1. Tập Test

| Model | MSE | RMSE | MAE | MAPE | R2 | Max_Error | Training_Time_Sec | Prediction_Time_Sec | RMSLE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP Regression | 707,274,319 | 26,595 | 15,563 | 9.0798 | 0.9078 | 219,460 | 2.8308 | 0.0017 | 0.1312 |
| Linear Regression | 524,508,114 | 22,902 | 15,076 | 9.2191 | 0.9316 | 119,187 | 0.0238 | 0.0002 | 0.1321 |
| Decision Tree | 2,052,631,258 | 45,306 | 27,102 | 15.6054 | 0.7324 | 304,141 | 0.0134 | 0.0002 | 0.2077 |
| Random Forest | 1,457,618,279 | 38,179 | 20,047 | 11.7208 | 0.8100 | 378,024 | 0.1735 | 0.0089 | 0.1705 |

### 4.2. 5-Fold CV (Train)

| Model | CV_RMSE_Mean | CV_MAE_Mean | CV_MAPE_Mean | CV_R2_Mean | CV_R2_Std | CV_RMSLE_Mean | CV_RMSLE_Std |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 34,068 | 19,212 | 10.6117 | 0.8049 | 0.0203 | 0.1539 | 0.0148 |
| MLP Regression | 36,522 | 16,716 | 9.4851 | 0.7518 | 0.1719 | 0.1386 | 0.0258 |
| Decision Tree | 42,371 | 26,552 | 15.1113 | 0.6977 | 0.0537 | 0.2032 | 0.0206 |
| Linear Regression | 53,026 | 18,492 | 10.8951 | 0.3514 | 0.8194 | 0.1659 | 0.0254 |

### 4.3. Ma trận xếp hạng (1 = tốt nhất)

| Model | Test MSE | Test RMSE | Test MAE | Test MAPE | Test R2 | Test Max_Error | Test RMSLE | CV R² | CV RMSLE | Mean rank |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP Regression | 2 | 2 | 2 | 1 | 2 | 2 | 1 | 2 | 1 | 1.6700 |
| Linear Regression | 1 | 1 | 1 | 2 | 1 | 1 | 2 | 4 | 3 | 1.7800 |
| Decision Tree | 4 | 4 | 4 | 4 | 4 | 3 | 4 | 3 | 4 | 3.7800 |
| Random Forest | 3 | 3 | 3 | 3 | 3 | 4 | 3 | 1 | 2 | 2.7800 |

Mô hình hạng 1 theo từng tiêu chí: **Test MSE** → Linear Regression; **Test RMSE** → Linear Regression; **Test MAE** → Linear Regression; **Test MAPE** → MLP Regression; **Test R2** → Linear Regression; **Test Max_Error** → Linear Regression; **Test RMSLE** → MLP Regression; **CV R²** → Random Forest; **CV RMSLE** → MLP Regression.

### 4.4. Thời gian (giây)

| Model | Training_Time_Sec | Prediction_Time_Sec (Test) | CV_Train_Time_Total_Sec |
| :--- | ---: | ---: | ---: |
| MLP Regression | 2.8308 | 0.0017 | 9.1842 |
| Linear Regression | 0.0238 | 0.0002 | 0.1015 |
| Decision Tree | 0.0134 | 0.0002 | 0.0516 |
| Random Forest | 0.1735 | 0.0089 | 0.7354 |

### 4.5. Nhận định dựa trên số liệu

1. **Không có mô hình thắng mọi tiêu chí.** Hạng trung bình thấp nhất là `MLP Regression` (1.67), nhưng mỗi mô hình đứng đầu ở một nhóm tiêu chí khác nhau (xem ma trận).
2. **MLP** tốt nhất về sai số tương đối (RMSLE và MAPE trên Test; RMSLE trên CV) nhưng chậm huấn luyện nhất (`2.8308s` so với `0.0238s` của Linear) và có R² CV dao động mạnh (`±0.172`).
3. **Linear Regression** đứng đầu Test về RMSE, MAE, R², Max_Error nhưng đứng cuối CV R² (`0.351`) vì bùng nổ sai số trước hai căn ngoại lai; điểm Test cao một phần vì cả hai ngoại lai thật (Id 524, 1299) đều nằm trong Train, còn căn duy nhất `GrLivArea > 4000` trong Test (Id 692) có giá `$755,000` tương xứng với diện tích.
4. **Random Forest** có CV R² cao nhất và ổn định nhất (`±0.020`) nhưng sai số Test lớn hơn MLP/Linear và `Max_Error` cao nhất (`$378,024`).
5. **Decision Tree** yếu nhất ở hầu hết chỉ số; chỉ hữu ích để diễn giải (độ quan trọng đặc trưng).
6. **Giới hạn:** Test chỉ có `292` mẫu và chênh lệch MLP–Linear trên RMSLE (`0.0009`) nhỏ hơn độ lệch chuẩn CV (`0.0258`), nên không đủ cơ sở tuyên bố MLP vượt Linear Regression.

## 5. Used data — Dữ liệu sử dụng

| Tập dữ liệu | Số mẫu | Vai trò |
|---|---:|---|
| Train | `1168` | Huấn luyện và 5-Fold CV |
| Test | `292` | So sánh cuối |
