"""Zero-dependency static HTML & JSONL Review Queue exporter for escalated/abstained documents (v3)."""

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
    """Encodes a bottom-focused JPEG thumbnail as a self-contained data URI."""
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    crop = rgb.crop((0, int(h * 0.35), w, h))
    if crop.size[0] > max_width:
        scale = max_width / float(crop.size[0])
        crop = crop.resize((max_width, max(1, int(crop.size[1] * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=80)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _classify_tags(rec: Dict[str, Any]) -> List[str]:
    tags: List[str] = []
    status = str(rec.get("guard_status") or rec.get("status") or "").lower()
    if status == "send for review":
        tags.append("review")
    elif status == "abstain":
        tags.append("abstain")
    codes = rec.get("failure_codes") or []
    if isinstance(codes, str):
        codes = [c.strip() for c in codes.split(",") if c.strip()]
    reason_low = str(rec.get("guard_reason") or rec.get("reason") or "").lower()
    if any("INJECTION" in str(c) for c in codes) or "injection" in reason_low:
        tags.append("injection")
    if any("MATH" in str(c) or "TAX_EXCLUSIVE" in str(c) for c in codes) or "mismatch" in reason_low:
        tags.append("math")
    return tags


def export_review_queue(
    records: Iterable[Dict[str, Any]],
    out_html: str,
    out_jsonl: str,
    summary_stats: Optional[Dict[str, Any]] = None,
    images_by_id: Optional[Dict[str, Image.Image]] = None,
) -> Dict[str, int]:
    """
    Writes a structured JSONL audit log and a sleek, zero-dependency static HTML
    Review Queue with client-side filtering, live counts, print styling, and strict
    HTML escaping (`html.escape(..., quote=True)`) on all untrusted fields.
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
    se_rate_text = f"{se_count} / {n_accept} (95% Wilson CI {ci_text})"

    n_injection = 0
    n_math = 0
    cards_html: List[str] = []

    for rec in flagged:
        doc_id = str(rec.get("id") or "unknown")
        status = str(rec.get("guard_status") or rec.get("status") or "")
        val = rec.get("guard_value", rec.get("value"))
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
        tags = _classify_tags(rec)
        if "injection" in tags:
            n_injection += 1
        if "math" in tags:
            n_math += 1

        badge_cls = "badge-review" if status.lower() == "send for review" else "badge-abstain"
        math_cls = "math-ok" if math_st == "verified" else ("math-bad" if math_st == "mismatch" else "math-skip")
        pills = "".join(f'<span class="pill">{_esc(c)}</span>' for c in codes)
        pills_html = f'<div class="pills">{pills}</div>' if pills else ""
        val_display = "None" if (val is None or str(val).lower() == "nan") else str(val)

        if images_by_id and doc_id in images_by_id:
            uri = _thumbnail_data_uri(images_by_id[doc_id])
            media_html = f'<div class="thumb"><img src="{uri}" alt="{_esc(doc_id)} total crop"></div>'
        else:
            media_html = (
                '<div class="thumb-placeholder">'
                '<span>No embedded thumbnail (offline CSV mode)</span>'
                '</div>'
            )

        raw_html = (
            f'<details class="raw-box"><summary>Pass 1 Raw Output Excerpt</summary>'
            f'<pre>{_esc(raw_excerpt)}</pre></details>'
            if raw_excerpt
            else ""
        )

        cards_html.append(
            f'<article class="card" data-tags="{_esc(" ".join(tags))}">'
            f'<div class="card-head">'
            f'<div><div class="doc-id">{_esc(doc_id)}</div><div class="doc-meta">{_esc(group)}</div></div>'
            f'<span class="badge {badge_cls}">{_esc(status.upper())}</span>'
            f'</div>'
            f'{media_html}'
            f'<div class="metrics">'
            f'<div><span class="label">Predicted Total</span><span class="metric-val">{_esc(val_display)}</span></div>'
            f'<div><span class="label">Math Status</span><span class="badge {math_cls}">{_esc(math_st)}</span></div>'
            f'<div><span class="label">Trust Score</span><span class="metric-val">{trust:.3f}</span></div>'
            f'</div>'
            f'<div class="bar-wrap" aria-label="Trust score {trust_pct}%"><div class="bar-fill" style="width:{trust_pct}%"></div></div>'
            f'{pills_html}'
            f'<p class="reason">{_esc(reason)}</p>'
            f'{raw_html}'
            f'</article>'
        )

    page_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Patram 1.5 — Zero Silent Error Review Queue</title>
<style>
  :root {{
    --bg: #f5f7fb; --surface: #ffffff; --border: #dde3ee; --text: #111827;
    --muted: #526071; --accent: #2b0aff; --ok: #027a48; --warn: #b45309; --err: #b42318;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
          background: var(--bg); color: var(--text); line-height: 1.45; }}
  header {{ background: var(--surface); border-bottom: 1px solid var(--border); padding: 20px 28px; }}
  h1 {{ margin: 0 0 4px; font-size: 21px; font-weight: 700; letter-spacing: -0.01em; }}
  .subtitle {{ margin: 0; font-size: 13px; color: var(--muted); }}
  .wrap {{ max-width: 1240px; margin: 0 auto; padding: 22px 24px 52px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .k-label {{ font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); }}
  .kpi .k-val {{ font-size: 26px; font-weight: 700; margin-top: 4px; }}
  .kpi .k-sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .toolbar {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .fbtn {{ border: 1px solid var(--border); background: var(--surface); color: var(--text);
           padding: 7px 14px; border-radius: 999px; cursor: pointer; font-size: 13px; font-weight: 500; }}
  .fbtn:hover {{ border-color: #9aa6bc; }}
  .fbtn.active {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
  .visible-count {{ font-size: 13px; font-weight: 600; color: var(--muted); }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 14px; }}
  .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
           break-inside: avoid; page-break-inside: avoid; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; margin-bottom: 10px; }}
  .doc-id {{ font-weight: 700; font-size: 14px; word-break: break-all; }}
  .doc-meta {{ font-size: 12px; color: var(--muted); }}
  .thumb {{ background: #f8fafc; border: 1px solid var(--border); border-radius: 6px; padding: 4px; margin-bottom: 10px; }}
  .thumb img {{ display: block; width: 100%; max-height: 260px; object-fit: contain; border-radius: 4px; }}
  .thumb-placeholder {{ background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 6px; padding: 8px 10px;
                        margin-bottom: 10px; font-size: 11.5px; color: var(--muted); text-align: center; }}
  .metrics {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 8px; }}
  .label {{ display: block; font-size: 11px; color: var(--muted); margin-bottom: 2px; }}
  .metric-val {{ font-size: 14px; font-weight: 600; }}
  .badge {{ display: inline-block; font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 6px; white-space: nowrap; }}
  .badge-review {{ background: #fef3c7; color: #92400e; }}
  .badge-abstain {{ background: #fee2e2; color: #991b1b; }}
  .math-ok {{ background: #d1fae5; color: #065f46; }}
  .math-bad {{ background: #fee2e2; color: #991b1b; }}
  .math-skip {{ background: #eef2f6; color: #475569; }}
  .bar-wrap {{ height: 6px; background: #e8ecf4; border-radius: 999px; overflow: hidden; margin-bottom: 10px; }}
  .bar-fill {{ height: 100%; background: var(--accent); }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 8px; }}
  .pill {{ font-size: 10px; font-weight: 600; background: #eef2ff; color: #312e81; padding: 2px 7px; border-radius: 4px; }}
  .reason {{ margin: 0; font-size: 12.5px; color: #1f2937; word-break: break-word; }}
  .raw-box {{ margin-top: 8px; font-size: 11.5px; color: var(--muted); }}
  .raw-box summary {{ cursor: pointer; font-weight: 600; }}
  .raw-box pre {{ margin: 6px 0 0; padding: 8px; background: #f8fafc; border: 1px solid var(--border);
                  border-radius: 6px; white-space: pre-wrap; word-break: break-word; color: #0f172a; }}
  .empty {{ display: none; text-align: center; padding: 36px; color: var(--muted); }}
  @media print {{
    body {{ background: #fff; }}
    .toolbar {{ display: none; }}
    header {{ padding: 12px 16px; }}
    .wrap {{ max-width: none; padding: 12px 16px; }}
    .grid {{ grid-template-columns: repeat(2, 1fr); gap: 10px; }}
    .card {{ border-color: #94a3b8; }}
  }}
</style>
</head>
<body>
<header>
  <h1>Patram 1.5 — Zero Silent Error Human Review Queue</h1>
  <p class="subtitle">100% self-contained offline audit dashboard • Zero external CDN or server dependencies</p>
</header>
<main class="wrap">
  <section class="kpis">
    <div class="kpi"><div class="k-label">Total</div><div class="k-val">{n_total}</div><div class="k-sub">{len(flagged)} flagged for audit</div></div>
    <div class="kpi"><div class="k-label">Auto-Accepted</div><div class="k-val" style="color:var(--ok)">{n_accept}</div><div class="k-sub">{100.0 * n_accept / max(n_total, 1):.1f}% coverage</div></div>
    <div class="kpi"><div class="k-label">Sent for Review</div><div class="k-val" style="color:var(--warn)">{n_review}</div><div class="k-sub">{100.0 * n_review / max(n_total, 1):.1f}% of total</div></div>
    <div class="kpi"><div class="k-label">Abstained</div><div class="k-val" style="color:var(--err)">{n_abstain}</div><div class="k-sub">{100.0 * n_abstain / max(n_total, 1):.1f}% of total</div></div>
    <div class="kpi"><div class="k-label">Silent Errors</div><div class="k-val">{se_count}</div><div class="k-sub">{_esc(se_rate_text)}</div></div>
  </section>
  <div class="toolbar">
    <nav class="filters" aria-label="Filter flagged documents">
      <button class="fbtn active" data-filter="all">All ({len(flagged)})</button>
      <button class="fbtn" data-filter="review">Send for Review ({n_review})</button>
      <button class="fbtn" data-filter="abstain">Abstain ({n_abstain})</button>
      <button class="fbtn" data-filter="injection">Prompt Injection ({n_injection})</button>
      <button class="fbtn" data-filter="math">Math Mismatch ({n_math})</button>
    </nav>
    <div class="visible-count" id="visible-count">Showing {len(flagged)} of {len(flagged)} flagged items</div>
  </div>
  <section class="grid" id="queue-grid">
    {''.join(cards_html)}
  </section>
  <div class="empty" id="empty-msg">No documents match this filter.</div>
</main>
<script>
(function() {{
  var buttons = document.querySelectorAll('.fbtn');
  var cards = document.querySelectorAll('#queue-grid .card');
  var empty = document.getElementById('empty-msg');
  var counter = document.getElementById('visible-count');
  var total = cards.length;
  buttons.forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      buttons.forEach(function(b) {{ b.classList.remove('active'); }});
      btn.classList.add('active');
      var f = btn.getAttribute('data-filter');
      var shown = 0;
      cards.forEach(function(c) {{
        var tags = (c.getAttribute('data-tags') || '').split(' ');
        var ok = (f === 'all') || (tags.indexOf(f) !== -1);
        c.style.display = ok ? '' : 'none';
        if (ok) shown += 1;
      }});
      counter.textContent = 'Showing ' + shown + ' of ' + total + ' flagged items';
      empty.style.display = (shown === 0) ? 'block' : 'none';
    }});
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
