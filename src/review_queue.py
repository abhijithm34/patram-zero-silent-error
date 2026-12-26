"""Zero-dependency static HTML & JSONL Audit Console exporter for escalated/abstained documents (v3)."""

import base64
import html
import io
import json
import os
from typing import Any, Dict, Iterable, List, Optional

from PIL import Image


def _esc(value: Any) -> str:
    """Strictly escapes any untrusted value for HTML text and quoted attribute contexts."""
    return html.escape(str(value), quote=True)


def _thumbnail_data_uri(pil_img: Image.Image, max_width: int = 440) -> str:
    """Encodes a full-document JPEG thumbnail as a self-contained data URI."""
    rgb = pil_img.convert("RGB")
    if rgb.size[0] > max_width:
        scale = max_width / float(rgb.size[0])
        rgb = rgb.resize((max_width, max(1, int(rgb.size[1] * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=80)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _classify_tags(rec: Dict[str, Any]) -> List[str]:
    tags: List[str] = []
    status = str(rec.get("guard_status") or rec.get("status") or "").lower()
    if status == "accept":
        tags.append("accept")
    elif status == "send for review":
        tags.append("review")
    elif status == "abstain":
        tags.append("abstain")
    codes = rec.get("failure_codes") or []
    if isinstance(codes, str):
        codes = [c.strip() for c in codes.split(",") if c.strip()]
    elif not isinstance(codes, (list, tuple)):
        codes = []
    reason_low = str(rec.get("guard_reason") or rec.get("reason") or "").lower()
    if any("INJECTION" in str(c) for c in codes) or "injection" in reason_low:
        tags.append("injection")
    if any("MATH" in str(c) or "TAX_EXCLUSIVE" in str(c) for c in codes) or "mismatch" in reason_low:
        tags.append("math")
    return tags


def _fmt_amount(val: Any) -> str:
    if val is None:
        return "—"
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return "—"
    try:
        num = float(s)
        if num == int(num):
            return f"{int(num):,}"
        return f"{num:,.2f}"
    except ValueError:
        return s


def export_review_queue(
    records: Iterable[Dict[str, Any]],
    out_html: str,
    out_jsonl: str,
    summary_stats: Optional[Dict[str, Any]] = None,
    images_by_id: Optional[Dict[str, Image.Image]] = None,
) -> Dict[str, int]:
    """
    Writes a structured JSONL audit log and a minimal, high-density, zero-dependency
    static HTML Audit Console with client-side filtering, instant search, expandable
    row details, print styling, and strict HTML escaping on all untrusted fields.
    """
    all_records = list(records)
    flagged = [
        r for r in all_records
        if str(r.get("guard_status") or r.get("status") or "").lower() != "accept"
    ]

    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)

    with open(out_jsonl, "w", encoding="utf-8") as fh:
        for rec in flagged:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    n_total = len(all_records)
    n_accept = sum(1 for r in all_records if str(r.get("guard_status") or r.get("status") or "").lower() == "accept")
    n_review = sum(1 for r in all_records if str(r.get("guard_status") or r.get("status") or "").lower() == "send for review")
    n_abstain = sum(1 for r in all_records if str(r.get("guard_status") or r.get("status") or "").lower() == "abstain")
    se_count = sum(1 for r in all_records if bool(r.get("guard_silent_err")))
    se_ci = (summary_stats or {}).get("silent_error_wilson_95_ci")
    ci_text = (
        f"[{se_ci[0] * 100:.1f}%, {se_ci[1] * 100:.1f}%]"
        if isinstance(se_ci, (list, tuple)) and len(se_ci) == 2
        else "n/a"
    )
    se_rate_text = f"{se_count} / {n_accept} · 95% CI {ci_text}"
    has_any_images = bool(images_by_id)
    mode_note = "Embedded thumbnails (all documents)" if has_any_images else "Offline CSV audit view (all documents)"

    n_injection = 0
    n_math = 0
    rows_html: List[str] = []

    def _row_order(r: Dict[str, Any]) -> int:
        s = str(r.get("guard_status") or r.get("status") or "").lower()
        return 0 if s == "send for review" else (1 if s == "abstain" else 2)

    display_records = sorted(all_records, key=_row_order)

    for idx, rec in enumerate(display_records):
        doc_id = str(rec.get("id") or "unknown")
        status = str(rec.get("guard_status") or rec.get("status") or "")
        status_low = status.lower()
        val = rec.get("guard_value", rec.get("value"))
        gt = rec.get("gt_total")
        trust = float(rec.get("guard_trust", rec.get("trust_score", 0.0)) or 0.0)
        trust_pct = max(0, min(100, int(round(trust * 100))))
        math_st = str(rec.get("guard_math") or rec.get("math_status") or "skipped")
        reason = str(rec.get("guard_reason") or rec.get("reason") or "")
        group = str(rec.get("group") or rec.get("layout") or "document")
        raw_excerpt = rec.get("raw_p1_excerpt") or (rec.get("pass1") or {}).get("raw_text") or ""
        if str(raw_excerpt).lower() == "nan":
            raw_excerpt = ""
        codes = rec.get("failure_codes") or []
        if isinstance(codes, str):
            codes = [c.strip() for c in codes.split(",") if c.strip()]
        elif not isinstance(codes, (list, tuple)):
            codes = []
        tags = _classify_tags(rec)
        if "injection" in tags:
            n_injection += 1
        if "math" in tags:
            n_math += 1

        if status_low == "accept":
            dot_cls = "dot-accept"
            status_label = "Accept"
        elif status_low == "send for review":
            dot_cls = "dot-review"
            status_label = "Review"
        else:
            dot_cls = "dot-abstain"
            status_label = "Abstain"
        math_cls = "m-ok" if math_st == "verified" else ("m-bad" if math_st == "mismatch" else "m-skip")
        val_display = _fmt_amount(val)
        gt_display = _fmt_amount(gt)
        search_blob = f"{doc_id} {group} {status} {math_st} {' '.join(str(c) for c in codes)} {reason}".lower()

        pills = "".join(f'<span class="code-tag">{_esc(c)}</span>' for c in codes)
        row_thumb_html = '<span class="no-thumb">—</span>'
        thumb_html = ""
        if images_by_id and doc_id in images_by_id:
            uri = _thumbnail_data_uri(images_by_id[doc_id])
            row_thumb_html = f'<img class="row-thumb lightbox-trigger" src="{uri}" alt="{_esc(doc_id)}" loading="lazy" title="Click to enlarge">'
            thumb_html = (
                f'<div class="detail-thumb">'
                f'<img class="lightbox-trigger" src="{uri}" alt="{_esc(doc_id)} total crop" title="Click to enlarge">'
                f'</div>'
            )

        raw_html = (
            f'<div class="detail-block">'
            f'<div class="detail-label">Pass 1 Raw Output Excerpt</div>'
            f'<pre class="raw-pre">{_esc(raw_excerpt)}</pre>'
            f'</div>'
            if raw_excerpt
            else ""
        )

        rows_html.append(
            f'<tr class="item-row" data-idx="{idx}" data-tags="{_esc(" ".join(tags))}" data-search="{_esc(search_blob)}">'
            f'<td class="col-status"><span class="status-pill {dot_cls}"><span class="dot"></span>{_esc(status_label)}</span></td>'
            f'<td class="col-thumb">{row_thumb_html}</td>'
            f'<td class="col-doc">'
            f'<div class="doc-id">{_esc(doc_id)}</div>'
            f'<div class="doc-group">{_esc(group)}</div>'
            f'</td>'
            f'<td class="col-num">{_esc(val_display)}</td>'
            f'<td class="col-num muted">{_esc(gt_display)}</td>'
            f'<td class="col-math"><span class="math-pill {math_cls}">{_esc(math_st)}</span></td>'
            f'<td class="col-trust">'
            f'<div class="trust-cell">'
            f'<div class="trust-track"><div class="trust-bar" style="width:{trust_pct}%"></div></div>'
            f'<span class="trust-num">{trust:.2f}</span>'
            f'</div>'
            f'</td>'
            f'<td class="col-reason">'
            f'{f"<div class=code-list>{pills}</div>" if pills else ""}'
            f'<div class="reason-line">{_esc(reason)}</div>'
            f'</td>'
            f'<td class="col-toggle"><button class="expand-btn" type="button" aria-expanded="false" aria-label="Toggle details">Details</button></td>'
            f'</tr>'
            f'<tr class="detail-row" data-parent="{idx}" hidden>'
            f'<td colspan="9">'
            f'<div class="detail-grid">'
            f'{thumb_html}'
            f'<div class="detail-main">'
            f'<div class="detail-block">'
            f'<div class="detail-label">Deterministic Verdict Reason</div>'
            f'<p class="detail-reason">{_esc(reason)}</p>'
            f'</div>'
            f'{raw_html}'
            f'</div>'
            f'</div>'
            f'</td>'
            f'</tr>'
        )

    page_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Review Queue — Patram Zero Silent Error (v3.0)</title>
<style>
  :root {{
    --bg: #f8f9fa;
    --surface: #ffffff;
    --surface-subtle: #f3f4f6;
    --border: #e5e7eb;
    --border-strong: #d1d5db;
    --ink: #111827;
    --ink-secondary: #4b5563;
    --ink-muted: #6b7280;
    --ok: #047857;
    --ok-bg: #ecfdf5;
    --warn: #b45309;
    --warn-bg: #fffbeb;
    --err: #b91c1c;
    --err-bg: #fef2f2;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; }}
  body {{
    font-family: var(--sans);
    background: var(--bg);
    color: var(--ink);
    font-size: 13.5px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }}
  .topbar {{
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 16px 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }}
  .brand {{ display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }}
  .brand h1 {{ margin: 0; font-size: 16px; font-weight: 600; letter-spacing: -0.015em; color: var(--ink); }}
  .version-tag {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--ink-secondary);
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 6px;
  }}
  .meta-line {{ font-size: 12px; color: var(--ink-muted); margin-top: 2px; }}
  .print-btn {{
    font-family: var(--sans);
    font-size: 12.5px;
    font-weight: 500;
    color: var(--ink);
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-radius: 6px;
    padding: 6px 12px;
    cursor: pointer;
  }}
  .print-btn:hover {{ background: var(--surface-subtle); }}
  .container {{ max-width: 1280px; margin: 0 auto; padding: 24px 28px 56px; }}
  .kpi-strip {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    margin-bottom: 20px;
    overflow: hidden;
  }}
  .kpi {{
    padding: 16px 18px;
    border-right: 1px solid var(--border);
  }}
  .kpi:last-child {{ border-right: none; }}
  .kpi-label {{
    font-size: 11.5px;
    font-weight: 500;
    color: var(--ink-muted);
    margin-bottom: 6px;
  }}
  .kpi-value {{
    font-size: 24px;
    font-weight: 600;
    letter-spacing: -0.025em;
    font-variant-numeric: tabular-nums;
    color: var(--ink);
  }}
  .kpi-sub {{
    font-size: 11.5px;
    color: var(--ink-muted);
    margin-top: 3px;
    font-variant-numeric: tabular-nums;
  }}
  .panel {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }}
  .toolbar {{
    padding: 12px 16px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    background: var(--surface);
  }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 4px; }}
  .fbtn {{
    font-family: var(--sans);
    font-size: 12.5px;
    font-weight: 500;
    color: var(--ink-secondary);
    background: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px 10px;
    cursor: pointer;
    font-variant-numeric: tabular-nums;
  }}
  .fbtn:hover {{ background: var(--surface-subtle); color: var(--ink); }}
  .fbtn.active {{
    background: var(--ink);
    color: #ffffff;
  }}
  .toolbar-right {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }}
  .search-input {{
    font-family: var(--sans);
    font-size: 12.5px;
    color: var(--ink);
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 10px;
    width: 220px;
    outline: none;
  }}
  .search-input:focus {{ border-color: var(--ink-muted); background: var(--surface); }}
  .visible-count {{
    font-size: 12px;
    color: var(--ink-muted);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; text-align: left; }}
  thead th {{
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-muted);
    background: #fafafa;
    border-bottom: 1px solid var(--border);
    padding: 10px 14px;
    white-space: nowrap;
  }}
  thead th.num-head {{ text-align: right; }}
  tbody tr.item-row {{
    border-bottom: 1px solid var(--border);
    transition: background 0.1s ease;
  }}
  tbody tr.item-row:hover {{ background: #fafafa; }}
  tbody td {{ padding: 11px 14px; vertical-align: middle; }}
  .col-status {{ width: 96px; white-space: nowrap; }}
  .status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    font-weight: 500;
    padding: 2px 8px;
    border-radius: 999px;
  }}
  .dot {{ width: 6px; height: 6px; border-radius: 50%; display: inline-block; }}
  .dot-accept {{ color: var(--ok); background: var(--ok-bg); }}
  .dot-accept .dot {{ background: var(--ok); }}
  .dot-review {{ color: var(--warn); background: var(--warn-bg); }}
  .dot-review .dot {{ background: var(--warn); }}
  .dot-abstain {{ color: var(--err); background: var(--err-bg); }}
  .dot-abstain .dot {{ background: var(--err); }}
  .col-thumb {{ width: 76px; padding: 6px 8px; }}
  .row-thumb {{
    width: 64px;
    height: 44px;
    object-fit: cover;
    border-radius: 4px;
    border: 1px solid var(--border);
    display: block;
    background: #fff;
  }}
  .lightbox-trigger {{ cursor: zoom-in; transition: opacity 0.12s ease; }}
  .lightbox-trigger:hover {{ opacity: 0.85; }}
  .lightbox {{
    display: none;
    position: fixed;
    inset: 0;
    z-index: 1000;
    background: rgba(17, 24, 39, 0.82);
    align-items: center;
    justify-content: center;
    padding: 24px;
  }}
  .lightbox.open {{ display: flex; }}
  .lightbox-inner {{
    position: relative;
    max-width: 92vw;
    max-height: 92vh;
    background: #fff;
    border-radius: 8px;
    padding: 10px;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .lightbox-inner img {{
    max-width: 88vw;
    max-height: 80vh;
    object-fit: contain;
    border-radius: 4px;
    display: block;
  }}
  .lightbox-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--ink-secondary);
  }}
  .lightbox-close {{
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink);
    border-radius: 5px;
    padding: 3px 10px;
    font-size: 12px;
    cursor: pointer;
  }}
  .lightbox-close:hover {{ background: var(--surface-subtle); }}
  .no-thumb {{ color: var(--ink-muted); font-size: 12px; display: inline-block; width: 64px; text-align: center; }}
  .col-doc {{ min-width: 195px; }}
  .doc-id {{ font-family: var(--mono); font-size: 12px; font-weight: 600; color: var(--ink); }}
  .doc-group {{ font-size: 11.5px; color: var(--ink-muted); margin-top: 1px; }}
  .col-num {{
    text-align: right;
    font-family: var(--mono);
    font-size: 12.5px;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  .muted {{ color: var(--ink-muted); }}
  .col-math {{ width: 88px; white-space: nowrap; }}
  .math-pill {{
    font-size: 11.5px;
    font-weight: 500;
    padding: 2px 7px;
    border-radius: 4px;
    border: 1px solid var(--border);
  }}
  .m-ok {{ color: var(--ok); background: var(--ok-bg); border-color: #a7f3d0; }}
  .m-bad {{ color: var(--err); background: var(--err-bg); border-color: #fecaca; }}
  .m-skip {{ color: var(--ink-muted); background: var(--surface-subtle); }}
  .col-trust {{ width: 108px; white-space: nowrap; }}
  .trust-cell {{ display: flex; align-items: center; gap: 8px; }}
  .trust-track {{ width: 48px; height: 4px; background: var(--border); border-radius: 999px; overflow: hidden; }}
  .trust-bar {{ height: 100%; background: var(--ink); }}
  .trust-num {{ font-family: var(--mono); font-size: 12px; color: var(--ink-secondary); font-variant-numeric: tabular-nums; }}
  .col-reason {{ min-width: 240px; max-width: 420px; }}
  .code-list {{ display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 3px; }}
  .code-tag {{
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 500;
    color: var(--ink-secondary);
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    padding: 1px 5px;
    border-radius: 3px;
  }}
  .reason-line {{
    font-size: 12px;
    color: var(--ink-secondary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 380px;
  }}
  .col-toggle {{ width: 72px; text-align: right; white-space: nowrap; }}
  .expand-btn {{
    font-family: var(--sans);
    font-size: 11.5px;
    font-weight: 500;
    color: var(--ink-secondary);
    background: transparent;
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 3px 8px;
    cursor: pointer;
  }}
  .expand-btn:hover {{ background: var(--surface-subtle); color: var(--ink); }}
  tr.detail-row {{ background: #fafafa; border-bottom: 1px solid var(--border); }}
  tr.detail-row td {{ padding: 14px 18px; }}
  .detail-grid {{ display: flex; gap: 18px; align-items: flex-start; flex-wrap: wrap; }}
  .detail-thumb {{ flex: 0 0 280px; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; background: var(--surface); }}
  .detail-thumb img {{ display: block; width: 100%; max-height: 240px; object-fit: contain; }}
  .detail-main {{ flex: 1 1 320px; min-width: 0; }}
  .detail-block {{ margin-bottom: 10px; }}
  .detail-block:last-child {{ margin-bottom: 0; }}
  .detail-label {{
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-muted);
    margin-bottom: 4px;
  }}
  .detail-reason {{ margin: 0; font-size: 12.5px; color: var(--ink); }}
  .raw-pre {{
    margin: 0;
    padding: 10px 12px;
    font-family: var(--mono);
    font-size: 11.5px;
    line-height: 1.5;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    white-space: pre-wrap;
    word-break: break-word;
    color: var(--ink);
    max-height: 200px;
    overflow: auto;
  }}
  .empty {{ display: none; text-align: center; padding: 40px 20px; color: var(--ink-muted); font-size: 13px; }}
  footer {{
    max-width: 1280px;
    margin: 0 auto;
    padding: 14px 28px 28px;
    font-size: 11.5px;
    color: var(--ink-muted);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }}
  @media (max-width: 900px) {{
    .kpi-strip {{ grid-template-columns: repeat(2, 1fr); }}
    .kpi {{ border-bottom: 1px solid var(--border); }}
    .container, .topbar, footer {{ padding-left: 16px; padding-right: 16px; }}
  }}
  @media print {{
    body {{ background: #fff; font-size: 11px; }}
    .print-btn, .toolbar, .col-toggle {{ display: none !important; }}
    .container {{ max-width: none; padding: 12px; }}
    .kpi-strip, .panel {{ border-color: #cbd5e1; }}
    .reason-line {{ white-space: normal; max-width: none; }}
    tr.detail-row {{ display: none !important; }}
  }}
</style>
</head>
<body>
<header class="topbar">
  <div>
    <div class="brand">
      <h1>Patram Zero Silent Error — Audit Queue</h1>
      <span class="version-tag">v3.0</span>
    </div>
    <div class="meta-line">{_esc(mode_note)} · Self-contained static HTML · Zero external dependencies</div>
  </div>
  <button class="print-btn" type="button" onclick="window.print()">Print / Save PDF</button>
</header>
<main class="container">
  <section class="kpi-strip" aria-label="Evaluation summary">
    <div class="kpi"><div class="kpi-label">Evaluated</div><div class="kpi-value">{n_total}</div><div class="kpi-sub">{len(flagged)} flagged</div></div>
    <div class="kpi"><div class="kpi-label">Auto-Accepted</div><div class="kpi-value" style="color:var(--ok)">{n_accept}</div><div class="kpi-sub">{100.0 * n_accept / max(n_total, 1):.1f}% coverage</div></div>
    <div class="kpi"><div class="kpi-label">Sent for Review</div><div class="kpi-value" style="color:var(--warn)">{n_review}</div><div class="kpi-sub">{100.0 * n_review / max(n_total, 1):.1f}% of total</div></div>
    <div class="kpi"><div class="kpi-label">Abstained</div><div class="kpi-value" style="color:var(--err)">{n_abstain}</div><div class="kpi-sub">{100.0 * n_abstain / max(n_total, 1):.1f}% of total</div></div>
    <div class="kpi"><div class="kpi-label">Silent Errors</div><div class="kpi-value">{se_count}</div><div class="kpi-sub">{_esc(se_rate_text)}</div></div>
  </section>

  <section class="panel">
    <div class="toolbar">
      <nav class="filters" aria-label="Filter documents">
        <button class="fbtn active" type="button" data-filter="all">All ({n_total})</button>
        <button class="fbtn" type="button" data-filter="accept">Accepted ({n_accept})</button>
        <button class="fbtn" type="button" data-filter="review">Send for Review ({n_review})</button>
        <button class="fbtn" type="button" data-filter="abstain">Abstain ({n_abstain})</button>
        <button class="fbtn" type="button" data-filter="injection">Prompt Injection ({n_injection})</button>
        <button class="fbtn" type="button" data-filter="math">Math Mismatch ({n_math})</button>
      </nav>
      <div class="toolbar-right">
        <input class="search-input" id="search-input" type="search" placeholder="Search ID, code, reason..." aria-label="Search documents">
        <span class="visible-count" id="visible-count">Showing {n_total} of {n_total} documents</span>
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Status</th>
            <th>Image</th>
            <th>Document</th>
            <th class="num-head">Predicted</th>
            <th class="num-head">Ground Truth</th>
            <th>Math</th>
            <th>Trust</th>
            <th>Codes &amp; Reason</th>
            <th></th>
          </tr>
        </thead>
        <tbody id="queue-body">
          {''.join(rows_html)}
        </tbody>
      </table>
    </div>
    <div class="empty" id="empty-msg">No flagged documents match the current filter.</div>
  </section>
</main>
<footer>
  <span>BharatGen Patram 1.5 (7B) · Track 3 — Zero Silent Errors</span>
  <span>All untrusted model strings HTML-escaped client-free</span>
</footer>
<div class="lightbox" id="lightbox" role="dialog" aria-modal="true" aria-label="Image preview">
  <div class="lightbox-inner">
    <img id="lightbox-img" src="" alt="">
    <div class="lightbox-bar">
      <span id="lightbox-caption"></span>
      <button class="lightbox-close" id="lightbox-close" type="button">Close (Esc)</button>
    </div>
  </div>
</div>
<script>
(function() {{
  var activeFilter = 'all';
  var buttons = document.querySelectorAll('.fbtn');
  var search = document.getElementById('search-input');
  var rows = document.querySelectorAll('#queue-body tr.item-row');
  var empty = document.getElementById('empty-msg');
  var counter = document.getElementById('visible-count');
  var total = rows.length;

  function apply() {{
    var q = (search.value || '').trim().toLowerCase();
    var shown = 0;
    rows.forEach(function(row) {{
      var idx = row.getAttribute('data-idx');
      var tags = (row.getAttribute('data-tags') || '').split(' ');
      var blob = row.getAttribute('data-search') || '';
      var matchTag = (activeFilter === 'all') || (tags.indexOf(activeFilter) !== -1);
      var matchQuery = !q || (blob.indexOf(q) !== -1);
      var visible = matchTag && matchQuery;
      row.style.display = visible ? '' : 'none';
      var detail = document.querySelector('tr.detail-row[data-parent="' + idx + '"]');
      if (detail && !visible) {{
        detail.hidden = true;
        var b = row.querySelector('.expand-btn');
        if (b) {{ b.setAttribute('aria-expanded', 'false'); b.textContent = 'Details'; }}
      }}
      if (visible) shown += 1;
    }});
    counter.textContent = 'Showing ' + shown + ' of ' + total + ' documents';
    empty.style.display = (shown === 0) ? 'block' : 'none';
  }}

  buttons.forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      buttons.forEach(function(b) {{ b.classList.remove('active'); }});
      btn.classList.add('active');
      activeFilter = btn.getAttribute('data-filter');
      apply();
    }});
  }});

  search.addEventListener('input', apply);

  document.querySelectorAll('.expand-btn').forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      var row = btn.closest('tr.item-row');
      var idx = row.getAttribute('data-idx');
      var detail = document.querySelector('tr.detail-row[data-parent="' + idx + '"]');
      var willOpen = detail.hidden;
      detail.hidden = !willOpen;
      btn.setAttribute('aria-expanded', willOpen ? 'true' : 'false');
      btn.textContent = willOpen ? 'Hide' : 'Details';
    }});
  }});

  var lb = document.getElementById('lightbox');
  var lbImg = document.getElementById('lightbox-img');
  var lbCap = document.getElementById('lightbox-caption');
  var lbClose = document.getElementById('lightbox-close');
  function closeLb() {{
    lb.classList.remove('open');
    lbImg.src = '';
  }}
  document.addEventListener('click', function(e) {{
    var t = e.target;
    if (t && t.classList && t.classList.contains('lightbox-trigger')) {{
      lbImg.src = t.src;
      lbImg.alt = t.alt || '';
      lbCap.textContent = t.alt || 'Document preview';
      lb.classList.add('open');
    }} else if (t === lb) {{
      closeLb();
    }}
  }});
  lbClose.addEventListener('click', closeLb);
  document.addEventListener('keydown', function(e) {{
    if (e.key === 'Escape' && lb.classList.contains('open')) closeLb();
  }});
}})();
</script>
</body>
</html>
"""
    with open(out_html, "w", encoding="utf-8") as fh:
        fh.write(page_html)

    return {
        "total": n_total,
        "flagged": len(flagged),
        "accept": n_accept,
        "review": n_review,
        "abstain": n_abstain,
        "injection": n_injection,
        "math": n_math,
    }
