# Model Card — `final_model.h5`

> [!WARNING]
> Mô hình này hiện **chỉ được phép chạy ở chế độ quan sát (`mode: "observe"`, không bỏ phiếu)** và **mặc định tắt (`enabled: false`)**. Không dùng điểm đầu ra làm xác suất website bị tấn công hoặc tự động nâng/hạ cảnh báo.

## 1. Định danh & Nguồn gốc hiện vật

| Thuộc tính | Giá trị đã xác minh |
| :--- | :--- |
| Tệp trong repo | `final_model.h5` |
| Kích thước tệp | `94,818,656` bytes (90.43 MiB) |
| Magic bytes | `b'\x89HDF\r\n\x1a\n'` (HDF5 thật, **không phải** Git LFS pointer) |
| SHA-256 | `86e87fd7410be63089f6c56719daf4ab4ab319e19da59e91d815f8337c9d865c` |
| Git blob ID | `0a981ada1ecc110ec321096dba0d6c4c8ceab931` |
| Nguồn gốc upstream đã đối chiếu | `J4FSec/In0ri` tại commit `a1fba0d` (`final_model.h5`, blob SHA khớp `0a981ada1ecc110ec321096dba0d6c4c8ceab931`, kích thước `94,818,656` bytes) |
| Mã suy luận tham chiếu upstream | `J4FSec/In0ri/blob/a1fba0d/checkdefaced.py` |
| Giấy phép quan sát được tại revision upstream | **GNU Affero General Public License v3.0 (AGPLv3)** (tại `J4FSec/In0ri/blob/a1fba0d/LICENSE`) |

**Lưu ý pháp lý & phạm vi bản quyền:**
- Giấy phép GNU AGPLv3 được quan sát trên kho nguồn `J4FSec/In0ri` tại commit `a1fba0d` (nơi chứa tệp `final_model.h5` trùng khớp).
- Tài liệu này **không tự gán giấy phép cho toàn bộ kho `Sskadii1/Web-deface-detect`** vì kho hiện chưa có tệp `LICENSE`.
- Trọng số gốc `final_model.h5` được **giữ nguyên**, không bị thay thế bằng `best.onnx`, không tải tự động từ nhánh `main` của upstream, không đóng gói lại hay xóa.
- Trọng số `*.h5` bị **loại khỏi Docker build context** qua `.dockerignore`. Nếu cần quan sát ML trong container, mount tệp ở chế độ chỉ đọc (`:ro`).

## 2. Kiến trúc & Metadata trích xuất trực tiếp bằng `h5py`

- `keras_version`: `2.4.0`
- `backend`: `tensorflow`
- Tên mô hình: `sequential_3` (`Sequential`)
- Cấu trúc lớp:
  1. `InputLayer` (`sequential_2_input`): `batch_input_shape = [None, 250, 250, 3]`, `dtype = float32`
  2. `Sequential` (`sequential_2`, augmentation khi huấn luyện):
     - `RandomFlip(mode="horizontal")`
     - `RandomRotation(factor=0.1, fill_mode="reflect", interpolation="bilinear")`
     - `RandomZoom(height_factor=0.1, fill_mode="reflect", interpolation="bilinear")`
  3. `Rescaling` (`rescaling_3`): `scale = 0.00392156862745098` (`1/255`), `offset = 0.0` (**chuẩn hóa đã nằm sẵn bên trong mô hình**)
  4. `Conv2D(16, 3x3, same, relu)` → `MaxPooling2D(2x2)`
  5. `Conv2D(32, 3x3, same, relu)` → `MaxPooling2D(2x2)`
  6. `Conv2D(64, 3x3, same, relu)` → `MaxPooling2D(2x2)`
  7. `Dropout(rate=0.2)` → `Flatten()`
  8. `Dense(128, activation="relu")`
  9. `Dense(5, activation="linear")` (**5 raw logits, KHÔNG có softmax**)
- `training_config`:
  - `loss`: `SparseCategoricalCrossentropy(from_logits=True)`
  - `metrics`: `sparse_categorical_accuracy`
  - `optimizer`: `Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-7, amsgrad=false)`
- Phân rã tham số & dung lượng nhóm HDF5:
  - `model_weights`: `7,896,869` tham số (`31,587,476` bytes = `30.12 MiB`)
  - `optimizer_weights`: `15,793,739` tham số (`63,174,960` bytes = `60.25 MiB`) — lưu trạng thái Adam không cần cho inference.

## 3. Metadata còn thiếu & khoảng trống cần lưu ý

| Metadata | Trạng thái trong `final_model.h5` |
| :--- | :--- |
| `class_names` / ánh xạ nhãn cho 5 đầu ra | **Thiếu** (không lưu trong HDF5 attributes) |
| Nguồn tập dữ liệu huấn luyện & ngày thu thập | **Thiếu** |
| Lịch sử huấn luyện / validation metrics | **Thiếu** |
| Ngưỡng hiệu chuẩn xác suất (calibration threshold) | **Thiếu** |
| Giải thích ý nghĩa các đầu ra chỉ số `2, 3, 4` | **Chưa giải nghĩa** — `checkdefaced.py` của In0ri chỉ ghi `class_names = ["clean", "defaced"]` dù `dense_5` có `units = 5` |

## 4. Hợp đồng suy luận an toàn trong `src/web_deface_detect/ml.py`

1. **Đầu vào:** Tensor RGB `float32` kích thước `(1, 250, 250, 3)`, dải pixel **`[0, 255]`** (tuyệt đối **không** chia `255.0` bên ngoài), resize rõ ràng bằng `PIL.Image.Resampling.BILINEAR`, chạy với `training=False`.
2. **Đầu ra:** Kiểm tra đúng shape `(1, 5)` và toàn bộ phần tử hữu hạn (loại `NaN`/`Inf`). Áp dụng **softmax ổn định số trên toàn bộ 5 phần tử**. Tuyệt đối **không** cắt `logits[:2]`, **không** áp dụng softmax hai lần, **không** đảo ngược chỉ số nhãn.
3. **Chính sách quyết định ML:**
   - Nếu `argmax` rơi vào `{2, 3, 4}` → `ml_status = "ABSTAIN"` (`ML_UNEXPLAINED_CLASS_DOMINANT`).
   - Nếu đồng hạng giữa các lớp cao nhất → `ml_status = "ABSTAIN"` (`ML_TIE`).
   - Khi `labels_verified = false` (mặc định) → `ml_status = "ABSTAIN"` (`ML_LABELS_UNVERIFIED`).
   - `ml_voting` luôn là `false` trong bản hiện tại: điểm ML không được nâng hay hạ `content_verdict` hay incident.
   - Phân biệt rõ `DISABLED` (tắt theo cấu hình) với `UNAVAILABLE` (thiếu TF, thiếu tệp, sai SHA-256, lỗi nạp an toàn).
4. **An toàn nạp tệp (kiểm chứng độc lập vòng 2):**
   - **Phát hiện quan trọng:** Đọc mã nguồn thực tế `tf_keras==2.22.0` (`tf_keras/src/saving/saving_api.py:251-306`) cho thấy cờ `safe_mode=True` **chỉ áp dụng cho định dạng `.keras` (v3 zip)** và bị **bỏ qua** đối với tệp HDF5 cũ (`.h5`). Do đó, **không được** coi `safe_mode=True` là bằng chứng đủ rằng tệp `.h5` an toàn.
   - Biện pháp giảm thiểu đã triển khai: `verify_h5_layer_allowlist()` dùng `h5py` đọc `model_config` **trước** khi gọi TensorFlow và từ chối mọi lớp ngoài danh sách cho phép (`ALLOWED_H5_LAYER_CLASSES`, ví dụ `Lambda` bị chặn với mã `ML_UNSAFE_LAYER_CLASS`).
   - Mã SHA-256 chỉ xác nhận khớp với mẫu đối chiếu, **không** thay thế cho đánh giá bảo mật đầy đủ. Chỉ nạp tệp HDF5 tin cậy đã kiểm tra trong môi trường ML cô lập, không truyền `custom_objects`.

## 5. Hạn chế & Rủi ro ML

- **Bằng chứng thực nghiệm trên mô hình thật (`.venv-ml`: Python 3.12.16, `tensorflow-cpu==2.22.0`, `tf-keras==2.22.0`, `safe_mode=True`):**
  - Ảnh trắng thuần `(255,255,255)`: logits `[1.1711, 5.1953, -80.2046, -83.5045, -84.8706]` → softmax `[0.017565, 0.982435, 0.0, 0.0, 0.0]` (`argmax=1`).
  - Ảnh đen thuần `(0,0,0)`: logits `[-17.4693, 6.1978, -210.6048, -220.5715, -207.715]` → softmax `[0.0, 1.0, 0.0, 0.0, 0.0]` (`argmax=1`).
  - Ảnh khối RGB: logits `[-24.0332, 37.454, -829.2768, -804.8583, -806.3607]` → softmax `[0.0, 1.0, 0.0, 0.0, 0.0]` (`argmax=1`).
  - Quan sát này củng cố giả thuyết rằng tập huấn luyện thực tế chỉ gán nhãn 2 lớp đầu (3 logit cuối bị đẩy sâu xuống âm), đồng thời cho thấy mô hình **rất thiếu hiệu chuẩn / quá tự tin (overconfident)** trên ảnh ngoài phân phối (kể cả ảnh trắng thuần cũng cho điểm `0.9824` ở chỉ số `1`).
- **Domain shift:** Mô hình năm 2021 được huấn luyện với ảnh chụp từ Selenium Firefox (maximize), trong khi công cụ mới dùng Playwright Chromium `1280×720`.
- **Kiến trúc nông & mất cân đối:** 3 lớp Conv nhỏ + `Flatten → Dense(128)` khiến hơn 99% tham số nằm ở lớp dense đầu tiên, dễ phụ thuộc vào bố cục pixel tuyệt đối và dễ cảnh báo giả với giao diện nền tối hợp lệ.
- **Chưa có kiểm chứng độ chính xác thực tế:** `REAL_WORLD_ACCURACY_UNVERIFIED` — chưa có tập dữ liệu kiểm thử độc lập đã gán nhãn theo website và thời gian.
