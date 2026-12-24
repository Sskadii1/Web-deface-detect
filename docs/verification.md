# Báo cáo kiểm chứng kỹ thuật — `Web-deface-detect` (P4.5: Sau Independent Code Review)

- **Repository gốc:** `https://github.com/Sskadii1/Web-deface-detect.git`
- **Commit gốc (`HEAD` trên `main`):** `ebc3f49567d41d461594c11b93a1c55084ae5a99`
- **Nhánh làm việc:** `feat/soc-deface-monitor` (thay đổi chưa commit, **chưa push**)
- **Trọng số gốc:** `final_model.h5` nguyên vẹn, SHA-256 `86e87fd7410be63089f6c56719daf4ab4ab319e19da59e91d815f8337c9d865c`

---

## 1. Tái hiện độc lập trước sửa (Phase A)

Chép nguyên bản `test_p45_review.py` từ `WebDeface_P45_Independent_Review.zip` vào `tests/test_p45_review.py` (không sửa assertion, không xfail/skip) và chạy bằng môi trường Python 3.12.16 sạch ngoài repo:

- `python -m pytest -q tests/test_p45_review.py --tb=short` → **`13 failed, 2 passed`**
- `python -m pytest -q -m "not e2e and not real_ml"` → **`13 failed, 47 passed, 5 deselected`**

Khớp chính xác 100% với báo cáo review độc lập P4.5.

---

## 2. Bảng đối chiếu sửa lỗi gốc (11 phát hiện / 13 ca thất bại)

| # | Phát hiện (từ P4.5 Review) | Nguyên nhân gốc & Thay đổi mã nguồn | Test chứng minh | Trạng thái |
| :-: | :--- | :--- | :--- | :---: |
| 1 | Lỗi `record_scan` nuốt mất `OPEN` (`scan_storage_error`) | Trước đây `insert_incident` commit riêng trước `record_scan`. Đã chuyển `MonitorStore` sang `isolation_level=None` + `transaction()` lồng nhau an toàn (schema v2 thêm `scan_events`, `baseline_history`, `incidents.baseline_id`, `alert_outbox` hỗ trợ `CLAIMED`/`DEAD_LETTER`). `engine.py` bọc incident + scan + `scan_events` + outbox trong **1 giao dịch SQLite**; mọi I/O ngoài (HTML, JSONL, console, webhook) chạy **sau commit**. | `test_scan_storage_error_cannot_silently_consume_open`, `test_post_commit_jsonl_and_html_failure_replay_after_restart`, `test_v1_to_v2_migration_preserves_existing_rows` | **PASS** |
| 2 | `CHANGED`/`REVIEW`/`NEEDS_BASELINE` không reset chuỗi sạch (3 ca) | `incidents.py` tăng bộ đếm trên nhánh sạch nhưng quên reset ở nhánh `OK` không phải `UNCHANGED`, thiếu kiểm tra `baseline_id` và lý do chưa đủ bằng chứng. Đã reset `consecutive_clean_count = 0` cho mọi lượt không đạt điều kiện sạch đầy đủ. | `test_clean_streak_must_be_consecutive_after_restart[CHANGED/REVIEW/NEEDS_BASELINE/INCONCLUSIVE]` | **PASS** |
| 3 | Đổi chữ ký bằng chứng ở mức `HIGH` không phát `UPDATE` | `incidents.py` khóa `material_change` bằng `prev_rank < 3`. Đã sửa so sánh `sig != inc["last_signature"]` để chuỗi `A → B → B` phát đúng 1 `UPDATE`. | `test_material_change_at_high_severity_updates_once` | **PASS** |
| 4 | `main_text_similarity=0.10` vẫn trả `UNCHANGED` | `decision.py` không đưa `text_major` / `main_text_similarity` vào `text_minor` và `has_any_change`. Đã bổ sung đầy đủ. | `test_major_main_content_change_cannot_be_unchanged` | **PASS** |
| 5 | Đổi liên kết nội bộ quan trọng (`/checkout`) trả `UNCHANGED` | `compare.py` chưa nhận `important_link_patterns`. Đã truyền từ `engine.py` sang `compare.py`, xét thêm/mất/đổi đích kể cả cùng domain → `IMPORTANT_LINK_CHANGED` → tối thiểu `REVIEW`. | `test_important_link_change_requires_review` | **PASS** |
| 6 | Mất ảnh toàn trang dưới màn hình vẫn trả `MATCHES_BASELINE` | `compare.py`/`decision.py` bỏ qua khi `current_full_path` thiếu hoặc bị cắt. Đã thêm `compared_scope` (`VIEWPORT_ONLY`/`FULL_PAGE`), `missing_coverage_reasons` (`BELOW_FOLD_UNCHECKED`), cấm trả `UNCHANGED` và cấm tăng bộ đếm sạch. | `test_missing_below_fold_image_is_not_full_match` | **PASS** |
| 7 | Chụp lại mâu thuẫn với nghi vấn đầu xóa mất `diff` và trả `UNCHANGED` | `engine.py` ghi đè `cap`/`decision` và xóa `diff_img_candidate`. Đã giữ **cả hai** `observations` (`observation_id`, `timestamp_utc`, `http_status`, `capture_status`, `diff_image_path`, `scores`), giữ diff đầu và trả `REVIEW` (`RECAPTURE_DISAGREEMENT`) hoặc `INCONCLUSIVE` (`RECAPTURE_FAILED`). | `test_recapture_disagreement_is_not_a_clean_scan`, `test_recapture_failure_preserves_both_attempts_and_statuses` | **PASS** |
| 8 | `rollback_baseline` nâng thẳng `DRAFT` lên `APPROVED` | `storage.py` chưa lọc `status == 'ARCHIVED'`, `approved_at_utc IS NOT NULL`, `target_id` và SHA-256 ảnh. Đã siết chặt toàn bộ + yêu cầu `approved_by`/`reason` + lưu `baseline_history`. *Ghi chú fixture:* cập nhật hash giả `"sha1"`/`"sha2"`/`"x"` trong `tests/test_incidents_storage.py` sang SHA-256 thật của file tạm. | `test_rollback_cannot_promote_unapproved_draft`, `test_rollback_rejects_wrong_target_missing_actor_bad_hash_and_logs_history` | **PASS** |
| 9 | Lỗi nội bộ worker trả exit code `0` ở CLI | `scheduler.py` trả `NETWORK_ERROR` lẫn với lỗi HTTP. Đã tách `capture_status="INTERNAL_ERROR"`, `internal_error=True`, log `stderr`, thêm `EXIT_INTERNAL_ERROR = 5` trong `cli.py`, đếm & log lỗi trong `watch`, thoát ngay khi danh sách target rỗng. | `test_internal_worker_error_must_reach_cli`, `test_watch_empty_targets_and_retention_protects_html_tmp_outside` | **PASS** |
| 10 | Gửi lại outbox đã `SENT` gọi `send_webhook_event` 2 lần | `alerts.py` chưa claim/kiểm tra trạng thái outbox trước khi gửi. Đã bổ sung `claim_outbox()` nguyên tử (`SENT`/`DEAD_LETTER`/`CLAIMED` bị bỏ qua), phân loại lỗi 4xx vĩnh viễn → `DEAD_LETTER`, giữ nguyên `Idempotency-Key` khi retry. | `test_sent_outbox_event_is_not_dispatched_twice`, `test_outbox_claim_lock_and_dead_letter_classification` | **PASS** |
| 11 | Ngưỡng `ssim_below_fold_review_max` từ config bị bỏ qua | `compare.py` hardcode `0.985`. Đã truyền `thresholds.ssim_below_fold_review_max` từ `engine.py` vào `compare.py` và kiểm tra thêm trong `decision.py`. | `test_below_fold_threshold_is_used` | **PASS** |
| 12 | `event_json` lượt khôi phục đồng thời có `incident_id=null` & retention chưa nối vào `watch` | `engine.py` nay gán `primary_incident_id` từ `transitions[0]` và ghi đầy đủ từng sự kiện vào `scan_events`. `WatchScheduler.run_maintenance()` gọi `flush_pending_events` + `enforce_retention` (dưới `write_lock`, bảo vệ HTML sự cố mở, `.tmp`, ngoài `evidence_dir`) + giới hạn xoay vòng JSONL (`max_jsonl_bytes`) và cảnh báo `max_db_bytes`. | `test_both_content_and_availability_recover_same_scan_with_valid_ids`, `test_watch_empty_targets_and_retention_protects_html_tmp_outside`, `test_jsonl_rotation_and_data_dir_env` | **PASS** |
| 13 | CI thiếu `workflow_dispatch`, `doctor` chưa thử Chromium, Compose/config lệch `/data` | Thêm `workflow_dispatch:` vào `ci.yml`, thêm `doctor --check-browser`, thêm `WEB_DEFACE_DATA_DIR=/data` trong `config.py`/`Dockerfile`/`docker-compose.yml`. | `test_doctor_check_browser_launches_sandboxed_chromium`, `test_jsonl_rotation_and_data_dir_env` | **PASS** *(Docker runtime vẫn `BLOCKED`)* |

---

## 3. Kết quả chạy kiểm thử sau sửa (Phase C)

| Môi trường | Lệnh | Kết quả |
| :--- | :--- | :--- |
| `venv_p45` (sạch ngoài repo, **không TF**, cài từ `requirements-core.txt`) | `ruff check src tests checker.py` | **`All checks passed!`** |
| `venv_p45` | `pytest -v tests/test_p45_review.py --tb=short` | **`15 passed, 0 failed`** (`1.03s`) |
| `venv_p45` | `pytest -v -m "not e2e and not real_ml" --junitxml=junit_core_p45.xml` | **`68 passed, 0 failed, 0 skipped, 6 deselected`** (`2.24s`) — *vượt mức tối thiểu 60/60* |
| `venv_p45` | `pytest -v -m e2e --junitxml=junit_e2e_p45.xml` | **`5 passed, 0 failed, 0 skipped, 69 deselected`** (`87.63s`, gồm 4 E2E gốc + `doctor --check-browser`, `chromium_sandbox=True`) |
| `.venv-ml` (cô lập, `tensorflow-cpu==2.22.0`, `tf-keras==2.22.0`, `h5py==3.14.0`) | `pytest tests/test_ml_real_h5.py -m real_ml -v --junitxml=junit_real_ml_p45.xml` | **`1 passed, 0 failed, 0 skipped`** (`9.28s`) |

---

## 4. Hạng mục chưa chứng minh / bị chặn

- **Docker CLI / daemon / container test:** **`BLOCKED`** (không có `docker` trên Windows host lẫn WSL2 `Ubuntu-24.04`).
- **GitHub Actions workflow từ xa:** **`NOT_RUN`** (không push để kích hoạt CI).
- **Cô lập mạng ngoài trình duyệt:** **`NETWORK_ISOLATION_UNVERIFIED`** (chỉ chứng minh chặn tầng ứng dụng qua `route.fetch(max_redirects=0)` và kiểm tra IP/scope).
- **Độ chính xác ML thực tế:** **`REAL_WORLD_ACCURACY_UNVERIFIED`** (chưa có tập dữ liệu độc lập được cấp phép; ML mặc định `DISABLED`, khi bật chỉ quan sát và không bỏ phiếu).
- **Chưa chuyển sang P5 / chưa sẵn sàng production.**
