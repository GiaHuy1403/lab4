# QUY TẮC LẬP TRÌNH, KIẾN TRÚC VÀ KIỂM ĐỊNH CHẤT LƯỢNG (LAB04 RULES)

## Quy tắc 1: Kế thừa kiến trúc của Lab04 mẫu (Boston Housing) có chọn lọc
- **Được kế thừa:** phân tách module trong `src/`, cấu hình tập trung `config.yaml`, theo dõi thực nghiệm bằng `Run_ID` (`logs/`, `progress_results/`, `reports/`), phong cách tài liệu 5 mục.
- **Phải đổi:** mọi chi tiết riêng của Boston (14 cột toàn số, `MEDV`, giới hạn giá 50k) được thay bằng xử lý riêng của Ames (cột phân loại, `NA` = "None", mục tiêu `log1p`, ngoại lai `GrLivArea`).

## Quy tắc 2: Bám sát đề Practice Exercise 4 và lý thuyết Chương 5
- Triển khai đủ **4 mô hình hồi quy**: `MLP Regression` (trọng tâm), `Linear Regression`, `Decision Tree`, `Random Forest`; tính `MSE`, `RMSE`, `MAE`, `MAPE`, `R²` (bổ sung `Max_Error`, `RMSLE`) trên cùng tập `Test`.
- Giải thích bản chất toán học: nơ-ron ($z = \sum w_i x_i + b$, $a = f(z)$), `ReLU`/`Linear`, Forward/Backpropagation, MSE, Adam, điều chuẩn `L2`, `Dropout`, `EarlyStopping`.

## Quy tắc 3: Code đơn giản, tường minh, dễ hiểu
- Mỗi module một trách nhiệm (`data_loader`, `eda`, `preprocess`, `model`, `train`, `evaluate`, `model_summary`, `visualize`, `tracking`, `report`, `pipeline`, `utils`); tên biến mang ý nghĩa học thuật (`X_train_scaled`, `X_val_scaled`, `X_test_scaled`, `y_pred`); không viết trùng logic giữa Notebook và `src/`.

## Quy tắc 4: Bắt buộc có docstring 5W1H cho mọi hàm
Mọi hàm trong `src/` có docstring **What / Why / Input / Output / How**. `docs/FILE_GUIDE.md` trích trực tiếp mục `What:` nên docstring phải đúng và cập nhật.

## Quy tắc 5: Trung thực thực nghiệm — không bịa kết quả
- Mọi bảng số liệu, `mlp_training_history.csv`, `test_predictions_latest.csv`, biểu đồ `.png`, nhật ký `.log` đều sinh từ lần chạy thật trên dữ liệu thật (`1460` bản ghi Ames).
- Ghi minh bạch môi trường trong `training_metadata.json`: backend MLP là **NumPy (NumpyMLP — tự cài Backprop/Adam)**; nhánh PyTorch chưa được kiểm chứng trong môi trường tạo bài.
- Báo cáo phải nêu giới hạn (Test nhỏ, chưa tinh chỉnh cây/rừng, kết quả có thể chênh khi đổi backend) và không khẳng định hơn kém khi chênh lệch nhỏ hơn độ lệch chuẩn giữa các fold.

## Quy tắc 6: Khả năng tái lập
Cố định `random_state = 42` trong `config.yaml`, áp dụng cho `random`, `numpy` (và `torch` khi dùng backend PyTorch) qua `set_global_seeds()`; hai lần chạy liên tiếp phải cho cùng kết quả.

## Quy tắc 7: Chống rò rỉ dữ liệu tuyệt đối
1. Chia `Train` (1168 mẫu) / `Test` (292 mẫu) **trước** mọi bước học tham số (imputer, scaler, encoder, ngưỡng cột thiếu, trung bình mục tiêu).
2. Chỉ `fit` trên Train; Test chỉ `transform`.
3. Tách `Validation` (234 mẫu = 20% Train) từ Train để giám sát `EarlyStopping`.
4. **Cấm** đưa dữ liệu Test vào `fit`/`validation_data`, vào tuning hay CV; Test chỉ mở ở `evaluate.py`. K-Fold fit bộ biến đổi riêng từng fold.

## Quy tắc 8: Xử lý ngoại lai và thiếu dữ liệu minh bạch
- Không xóa ngoại lai âm thầm: chỉ kiểm toán IQR/Z-Score. Nếu loại bỏ, phải nêu rõ, chỉ quyết định dựa trên Train/CV, và báo cáo kết quả trước/sau.
- `NA` ở cột phân loại là thông tin ("không có"), không được gán bằng giá trị phổ biến nhất.
