"""Static local HTML incident/scan report generator.

Security guarantees:
- Strict Content-Security-Policy meta tag (no scripts, no remote fetches).
- All dynamic values are escaped via html.escape().
- Zero live HTML, scripts, iframes, or external resources from monitored pages.
- Images are referenced as relative local files or optional inline PNG data URIs.
"""

from __future__ import annotations

import base64
import html
import json
import os
from pathlib import Path
from typing import Any

from .evidence import atomic_write_text
from .network_policy import redact_text, redact_url


def _img_src(path: str | None, *, embed_images: bool, output_dir: Path | None = None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    if embed_images:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    if output_dir is not None:
        return os.path.relpath(p.resolve(), output_dir.resolve()).replace("\\", "/")
    return p.name


def render_html_report(
    *,
    event: dict[str, Any],
    baseline_meta: dict[str, Any] | None,
    diff_summary: dict[str, Any] | None,
    baseline_image_path: str | None = None,
    current_image_path: str | None = None,
    diff_image_path: str | None = None,
    output_path: str | Path,
    embed_images: bool = True,
) -> Path:
    """Write a self-contained, escaped static HTML report."""
    esc = html.escape
    target_id = esc(str(event.get("target_id", "")))
    scan_id = esc(str(event.get("scan_id", "")))
    ts = esc(str(event.get("timestamp_utc", "")))
    capture_status = esc(str(event.get("capture_status", "")))
    verdict = esc(str(event.get("content_verdict", "")))
    ml_status = esc(str(event.get("ml_status", "")))
    baseline_id = esc(str(event.get("baseline_id") or "—"))
    incident_id = esc(str(event.get("incident_id") or "—"))
    url_safe = esc(redact_url(str(event.get("url", ""))))

    reasons = event.get("reason_codes") or []
    reason_pills = " ".join(
        f"<span class='pill'>{esc(str(r))}</span>" for r in reasons
    ) or "<span class='muted'>—</span>"

    scores = event.get("scores") or {}
    score_rows = "".join(
        f"<tr><th>{esc(str(k))}</th><td>{esc(str(v))}</td></tr>"
        for k, v in scores.items()
    ) or "<tr><td colspan='2' class='muted'>Không có dữ liệu so sánh</td></tr>"

    thresholds = event.get("thresholds") or {}
    threshold_json = esc(json.dumps(thresholds, indent=2, ensure_ascii=False))

    ml_detail = event.get("ml_detail") or {}
    ml_json = esc(json.dumps(ml_detail, indent=2, ensure_ascii=False)) if ml_detail else "—"

    baseline_json = (
        esc(json.dumps(baseline_meta, indent=2, ensure_ascii=False))
        if baseline_meta
        else "Chưa có bản chuẩn được duyệt"
    )

    diff_clean = dict(diff_summary or {})
    if "text_preview_before" in diff_clean:
        diff_clean["text_preview_before"] = redact_text(str(diff_clean["text_preview_before"]))
    if "text_preview_after" in diff_clean:
        diff_clean["text_preview_after"] = redact_text(str(diff_clean["text_preview_after"]))
    diff_json = (
        esc(json.dumps(diff_clean, indent=2, ensure_ascii=False))
        if diff_clean
        else "Không có bản tóm tắt diff"
    )

    out_parent = Path(output_path).resolve().parent
    cards = []
    for label, p in (
        ("Ảnh bản chuẩn (Before)", baseline_image_path),
        ("Ảnh hiện tại (After)", current_image_path),
        ("Ảnh đánh dấu khác biệt (Diff)", diff_image_path),
    ):
        src = _img_src(p, embed_images=embed_images, output_dir=out_parent)
        if src:
            cards.append(
                f"<div class='img-card'><h3>{esc(label)}</h3>"
                f"<img alt='{esc(label)}' src='{esc(src)}' /></div>"
            )
        else:
            cards.append(
                f"<div class='img-card'><h3>{esc(label)}</h3>"
                f"<p class='muted'>Không có ảnh bằng chứng.</p></div>"
            )
    images_html = "\n".join(cards)

    verdict_cls = {
        "UNCHANGED": "ok",
        "CHANGED": "warn",
        "REVIEW": "warn",
        "SUSPECTED_DEFACEMENT": "danger",
        "NEEDS_BASELINE": "info",
        "INCONCLUSIVE": "info",
    }.get(str(event.get("content_verdict", "")), "info")

    doc = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline';" />
<title>Báo cáo giám sát — {target_id} ({verdict})</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; line-height: 1.5; }}
  h1, h2, h3 {{ margin: 0 0 10px 0; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 16px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }}
  .img-card {{ background: #0b1220; border: 1px solid #334155; border-radius: 8px; padding: 10px; }}
  .img-card img {{ max-width: 100%; border-radius: 6px; border: 1px solid #475569; }}
  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid #334155; font-size: 14px; }}
  th {{ color: #94a3b8; width: 42%; }}
  pre {{ background: #0b1220; border: 1px solid #334155; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 12px; color: #cbd5e1; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-weight: 700; font-size: 13px; }}
  .ok {{ background: #14532d; color: #bbf7d0; }}
  .warn {{ background: #78350f; color: #fde68a; }}
  .danger {{ background: #7f1d1d; color: #fecaca; }}
  .info {{ background: #1e3a8a; color: #bfdbfe; }}
  .pill {{ display: inline-block; background: #334155; color: #e2e8f0; padding: 2px 8px; border-radius: 6px; margin: 2px 4px 2px 0; font-size: 12px; font-family: monospace; }}
  .muted {{ color: #94a3b8; font-size: 13px; }}
  .disclaimer {{ background: #3b0764; border: 1px solid #7e22ce; padding: 10px 14px; border-radius: 8px; margin-bottom: 16px; font-size: 13px; }}
</style>
</head>
<body>
  <h1>Báo cáo bằng chứng giám sát thay đổi website</h1>
  <p class="muted">Báo cáo tĩnh ngoại tuyến — Không chứa HTML sống, script hay tài nguyên từ website mục tiêu.</p>
  <div class="disclaimer">
    <strong>Lưu ý:</strong> Kết luận tự động chỉ mang tính <em>nghi vấn</em> (SUSPECTED_DEFACEMENT) để hỗ trợ người vận hành SOC rà soát. Công cụ không tự suy diễn quyền thay đổi nội dung chỉ từ điểm khác biệt. Ngưỡng mặc định là giả định thử nghiệm chưa hiệu chuẩn trên dữ liệu thực tế.
  </div>

  <div class="card">
    <h2>Tóm tắt sự kiện</h2>
    <table>
      <tr><th>Target ID</th><td>{target_id}</td></tr>
      <tr><th>URL (đã che thông tin nhạy cảm)</th><td><code>{url_safe}</code></td></tr>
      <tr><th>Scan ID</th><td><code>{scan_id}</code></td></tr>
      <tr><th>Thời điểm (UTC)</th><td>{ts}</td></tr>
      <tr><th>Trạng thái thu thập (capture_status)</th><td><code>{capture_status}</code></td></tr>
      <tr><th>Kết luận nội dung (content_verdict)</th><td><span class="badge {verdict_cls}">{verdict}</span></td></tr>
      <tr><th>Trạng thái ML (ml_status)</th><td><code>{ml_status}</code></td></tr>
      <tr><th>Baseline ID</th><td><code>{baseline_id}</code></td></tr>
      <tr><th>Incident ID</th><td><code>{incident_id}</code></td></tr>
      <tr><th>Mã lý do (reason_codes)</th><td>{reason_pills}</td></tr>
    </table>
  </div>

  <div class="card">
    <h2>So sánh hình ảnh</h2>
    <div class="grid">
      {images_html}
    </div>
  </div>

  <div class="card">
    <h2>Chỉ số đo lường</h2>
    <table>{score_rows}</table>
  </div>

  <div class="card">
    <h2>Tóm tắt thay đổi (Diff Summary)</h2>
    <pre>{diff_json}</pre>
  </div>

  <div class="grid">
    <div class="card">
      <h3>Thông tin bản chuẩn (Baseline)</h3>
      <pre>{baseline_json}</pre>
    </div>
    <div class="card">
      <h3>Quan sát ML (chỉ quan sát, không bỏ phiếu)</h3>
      <pre>{ml_json}</pre>
    </div>
  </div>

  <div class="card">
    <h3>Ngưỡng và phiên bản quy tắc</h3>
    <pre>{threshold_json}</pre>
  </div>
</body>
</html>
"""
    return atomic_write_text(output_path, doc)
