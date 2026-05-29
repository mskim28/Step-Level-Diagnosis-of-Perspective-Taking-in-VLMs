"""
Visualize 3 conditions (cond1/cond2/cond3) for a single model.
Groups samples by correct/incorrect within each condition,
with cross-tab breakdowns (premise direction x question type).
"""

import json
import os
import re
import base64
import argparse
from collections import Counter
from html import escape

IMAGE_BASE = "/home/minseokim/project/SpinBench/data"

COND_META = {
    "cond1": {
        "label": "Cond1: Premise + No Image",
        "short": "Text-only w/ premise",
        "color": "#6f42c1",
        "bg": "#f5f0ff",
    },
    "cond2": {
        "label": "Cond2: Premise + Image",
        "short": "Image w/ premise",
        "color": "#0d6efd",
        "bg": "#f0f4ff",
    },
    "cond3": {
        "label": "Cond3: No Premise + Image",
        "short": "Image w/o premise",
        "color": "#fd7e14",
        "bg": "#fff8f0",
    },
}


def image_to_base64(image_path):
    ext = os.path.splitext(image_path)[1].lower()
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}.get(ext.strip("."), "image/png")
    try:
        with open(image_path, "rb") as f:
            data = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime};base64,{data}"
    except FileNotFoundError:
        return ""


def load_samples(filepath):
    samples = []
    with open(filepath) as f:
        for i, line in enumerate(f):
            if i == 0:
                continue
            samples.append(json.loads(line))
    return samples


def classify_question_type(problem_text):
    lower = problem_text.lower()
    if "appears on the left" in lower:
        return "asks_left"
    elif "closer to the viewer" in lower:
        return "asks_closer"
    return "other"


def extract_premise_dir(task_type):
    m = re.search(r"w[o]?_premise_(back|left|right)", task_type)
    return m.group(1) if m else "unknown"


PREMISE_SHORT = {"back": "back (180)", "left": "left (90 L)", "right": "right (90 R)"}
QTYPE_SHORT = {"asks_closer": "closer?", "asks_left": "on left?", "other": "other"}


def compute_cross_table(samples):
    premise_counts = Counter()
    qtype_counts = Counter()
    cross = Counter()
    for s in samples:
        p = extract_premise_dir(s.get("task_type", ""))
        q = classify_question_type(s["original_entry"]["problem"])
        premise_counts[p] += 1
        qtype_counts[q] += 1
        cross[(p, q)] += 1
    return premise_counts, qtype_counts, cross


def render_cross_table(samples):
    premise_counts, qtype_counts, cross = compute_cross_table(samples)
    n = len(samples)
    if n == 0:
        return ""
    premise_order = ["back", "left", "right"]
    qtype_order = ["asks_closer", "asks_left"]

    rows = ""
    for p in premise_order:
        cells = ""
        for q in qtype_order:
            c = cross.get((p, q), 0)
            cells += f"<td>{c}</td>"
        pt = premise_counts.get(p, 0)
        cells += f"<td class='row-total'>{pt}</td>"
        rows += f"<tr><td class='row-label'>{PREMISE_SHORT.get(p, p)}</td>{cells}</tr>"

    col_totals = ""
    for q in qtype_order:
        col_totals += f"<td class='col-total'>{qtype_counts.get(q, 0)}</td>"
    col_totals += f"<td class='grand-total'>{n}</td>"

    return f"""
    <div class="breakdown-panel">
      <table class="breakdown-table">
        <thead><tr><th></th><th>closer?</th><th>on left?</th><th>Total</th></tr></thead>
        <tbody>
          {rows}
          <tr class="totals-row"><td class="row-label">Total</td>{col_totals}</tr>
        </tbody>
      </table>
    </div>"""


def render_sample_card(sample, idx, cond_key):
    entry = sample["original_entry"]
    problem = entry["problem"].replace("<image>", "").strip()
    is_correct = bool(sample["is_correct"])
    cls = "correct" if is_correct else "wrong"

    images_html = ""
    for img_rel in entry.get("images", []):
        img_path = os.path.join(IMAGE_BASE, img_rel)
        b64 = image_to_base64(img_path)
        if b64:
            images_html += f'<img src="{b64}" class="sample-img" />'
        else:
            images_html += f'<div class="img-missing">Image not found: {escape(img_rel)}</div>'

    if not images_html and cond_key == "cond1":
        images_html = '<div class="img-missing" style="color:#6f42c1;">No image (text-only condition)</div>'

    premise_dir = extract_premise_dir(sample.get("task_type", ""))
    qtype = classify_question_type(entry["problem"])

    return f"""
    <div class="sample-card">
      <div class="card-header">
        <span class="sample-idx">#{idx + 1}</span>
        <span class="sample-index">index: {escape(str(entry['metadata'].get('index','')))}</span>
        <span class="tag premise-tag">{escape(premise_dir)}</span>
        <span class="tag qtype-tag">{escape(QTYPE_SHORT.get(qtype, qtype))}</span>
        <span class="tag task-tag">{escape(sample['task_type'][-30:])}</span>
      </div>
      <div class="card-body">
        <div class="img-col">{images_html}</div>
        <div class="info-col">
          <div class="question-box">
            <div class="label">Question</div>
            <div class="question-text">{escape(problem)}</div>
          </div>
          <div class="answer-row">
            <div class="answer-box gt">
              <div class="label">Ground Truth</div>
              <div class="answer-value">{escape(sample['ground_truth'])}</div>
            </div>
            <div class="answer-box {cls}">
              <div class="label">Model Answer</div>
              <div class="answer-value">{escape(str(sample['extracted_answer']))}</div>
              <div class="full-response">{escape(str(sample['model_response'])[:300])}</div>
            </div>
          </div>
        </div>
      </div>
    </div>"""


def render_html(model_name, cond_data):
    """
    cond_data: dict of {cond_key: list_of_samples}
    """
    # Build sections
    sections_html = ""
    summary_chips = ""

    for cond_key in ["cond1", "cond2", "cond3"]:
        samples = cond_data.get(cond_key, [])
        if not samples:
            continue
        meta = COND_META[cond_key]
        correct = [s for s in samples if s["is_correct"]]
        wrong = [s for s in samples if not s["is_correct"]]
        total = len(samples)
        acc = len(correct) / total if total else 0

        summary_chips += f"""
        <div class="summary-chip" style="background: {meta['bg']}; border-left: 4px solid {meta['color']};">
          <div class="chip-title" style="color: {meta['color']};">{meta['label']}</div>
          <div class="chip-stats">
            {len(correct)} correct / {len(wrong)} wrong / {total} total
            <span class="chip-acc">({acc:.1%})</span>
          </div>
        </div>"""

        # Correct subsection
        correct_cards = ""
        for i, s in enumerate(correct):
            correct_cards += render_sample_card(s, i, cond_key)
        correct_cross = render_cross_table(correct)

        # Wrong subsection
        wrong_cards = ""
        for i, s in enumerate(wrong):
            wrong_cards += render_sample_card(s, i, cond_key)
        wrong_cross = render_cross_table(wrong)

        sections_html += f"""
        <div class="cond-section" id="{cond_key}">
          <div class="cond-header" style="border-left: 5px solid {meta['color']}; background: {meta['bg']};">
            <span class="cond-label" style="color: {meta['color']};">{meta['label']}</span>
            <span class="cond-acc">{acc:.1%} accuracy ({len(correct)}/{total})</span>
          </div>

          <div class="sub-section">
            <div class="sub-header correct-header" onclick="toggleSection('{cond_key}_correct')">
              <span class="sub-icon">&#10003;</span>
              <span class="sub-label">Correct</span>
              <span class="sub-count">{len(correct)} samples</span>
              <span class="toggle-arrow" id="arrow-{cond_key}_correct">&#9660;</span>
            </div>
            <div class="sub-body" id="body-{cond_key}_correct">
              {correct_cross}
              {correct_cards}
            </div>
          </div>

          <div class="sub-section">
            <div class="sub-header wrong-header" onclick="toggleSection('{cond_key}_wrong')">
              <span class="sub-icon">&#10007;</span>
              <span class="sub-label">Wrong</span>
              <span class="sub-count">{len(wrong)} samples</span>
              <span class="toggle-arrow" id="arrow-{cond_key}_wrong">&#9660;</span>
            </div>
            <div class="sub-body" id="body-{cond_key}_wrong">
              {wrong_cross}
              {wrong_cards}
            </div>
          </div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{escape(model_name)} — 3-Condition Comparison</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #f0f2f5; color: #1a1a2e; line-height: 1.5; padding: 20px; max-width: 1200px; margin: 0 auto; }}

  h1 {{ text-align: center; margin: 10px 0 5px; font-size: 1.6em; }}
  .subtitle {{ text-align: center; color: #666; margin-bottom: 20px; font-size: 0.95em; }}

  /* Summary */
  .summary-bar {{ display: flex; justify-content: center; gap: 16px; margin-bottom: 28px; flex-wrap: wrap; }}
  .summary-chip {{
    padding: 12px 20px; border-radius: 10px; min-width: 220px;
  }}
  .chip-title {{ font-weight: 700; font-size: 0.9em; margin-bottom: 4px; }}
  .chip-stats {{ font-size: 0.85em; color: #444; }}
  .chip-acc {{ font-weight: 700; }}

  /* Condition sections */
  .cond-section {{ margin-bottom: 24px; }}
  .cond-header {{
    padding: 14px 20px; border-radius: 8px; display: flex; align-items: center;
    gap: 16px; font-size: 1.05em; margin-bottom: 8px;
  }}
  .cond-label {{ font-weight: 800; font-size: 1.1em; }}
  .cond-acc {{ font-size: 0.9em; color: #555; margin-left: auto; font-weight: 600; }}

  /* Sub-sections (correct / wrong) */
  .sub-section {{ margin-bottom: 6px; }}
  .sub-header {{
    padding: 10px 20px; border-radius: 6px; cursor: pointer;
    display: flex; align-items: center; gap: 10px; font-size: 0.95em;
    transition: opacity 0.2s;
  }}
  .sub-header:hover {{ opacity: 0.8; }}
  .correct-header {{ background: #f0fff4; border-left: 4px solid #28a745; }}
  .wrong-header {{ background: #fff5f5; border-left: 4px solid #dc3545; }}
  .sub-icon {{ font-size: 1.1em; font-weight: 700; }}
  .correct-header .sub-icon {{ color: #28a745; }}
  .wrong-header .sub-icon {{ color: #dc3545; }}
  .sub-label {{ font-weight: 700; flex: 1; }}
  .sub-count {{ color: #666; font-size: 0.85em; }}
  .toggle-arrow {{ font-size: 0.8em; transition: transform 0.3s; }}
  .toggle-arrow.collapsed {{ transform: rotate(-90deg); }}
  .sub-body {{ padding: 6px 0; }}
  .sub-body.hidden {{ display: none; }}

  /* Sample cards */
  .sample-card {{
    background: #fff; border-radius: 10px; margin: 8px 0; padding: 14px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08); border: 1px solid #e8e8e8;
  }}
  .card-header {{
    display: flex; align-items: center; gap: 10px; margin-bottom: 10px;
    padding-bottom: 8px; border-bottom: 1px solid #eee; font-size: 0.83em; color: #888;
    flex-wrap: wrap;
  }}
  .sample-idx {{ font-weight: 700; color: #333; }}
  .tag {{ padding: 2px 8px; border-radius: 4px; font-size: 0.78em; }}
  .premise-tag {{ background: #e2e3f1; color: #444; }}
  .qtype-tag {{ background: #d4edda; color: #2d6a3f; }}
  .task-tag {{ background: #e9ecef; color: #555; }}

  .card-body {{ display: flex; gap: 18px; }}
  .img-col {{ flex: 0 0 240px; display: flex; flex-direction: column; align-items: center; }}
  .sample-img {{ max-width: 240px; max-height: 240px; border-radius: 6px; border: 1px solid #ddd; }}
  .img-missing {{ color: #999; font-size: 0.85em; text-align: center; padding: 40px 10px;
                  background: #f8f8f8; border-radius: 6px; width: 240px; }}
  .info-col {{ flex: 1; min-width: 0; }}

  .question-box {{ margin-bottom: 10px; }}
  .question-box .label {{ font-weight: 700; font-size: 0.78em; color: #888; text-transform: uppercase;
                          letter-spacing: 0.5px; margin-bottom: 3px; }}
  .question-text {{ background: #f8f9fa; padding: 10px 14px; border-radius: 6px; font-size: 0.9em;
                    white-space: pre-wrap; word-break: break-word; }}

  .answer-row {{ display: flex; gap: 10px; flex-wrap: wrap; }}
  .answer-box {{
    flex: 1; min-width: 140px; padding: 10px 14px; border-radius: 8px; border: 2px solid #ddd;
  }}
  .answer-box .label {{ font-size: 0.73em; color: #888; text-transform: uppercase;
                        letter-spacing: 0.5px; margin-bottom: 3px; font-weight: 600; }}
  .answer-box .answer-value {{ font-size: 1.3em; font-weight: 700; }}
  .answer-box .full-response {{ font-size: 0.76em; color: #666; margin-top: 4px;
                                max-height: 60px; overflow-y: auto; word-break: break-word; }}
  .answer-box.gt {{ border-color: #6c757d; background: #f8f9fa; }}
  .answer-box.gt .answer-value {{ color: #333; }}
  .answer-box.correct {{ border-color: #28a745; background: #f0fff4; }}
  .answer-box.correct .answer-value {{ color: #28a745; }}
  .answer-box.wrong {{ border-color: #dc3545; background: #fff5f5; }}
  .answer-box.wrong .answer-value {{ color: #dc3545; }}

  /* Breakdown table */
  .breakdown-panel {{
    margin: 8px 0 14px; padding: 12px 18px; background: #fff; border-radius: 8px;
    border: 1px solid #e0e0e0; display: inline-block;
  }}
  .breakdown-table {{ border-collapse: collapse; font-size: 0.83em; }}
  .breakdown-table th {{
    padding: 5px 12px; text-align: center; font-weight: 700; color: #555;
    border-bottom: 2px solid #ddd; font-size: 0.88em;
  }}
  .breakdown-table td {{ padding: 4px 12px; text-align: center; border-bottom: 1px solid #eee; }}
  .breakdown-table .row-label {{ text-align: left; font-weight: 600; color: #444; padding-right: 16px; }}
  .breakdown-table .row-total {{ font-weight: 700; color: #333; background: #f8f9fa; }}
  .breakdown-table .col-total {{ font-weight: 700; color: #333; }}
  .breakdown-table .grand-total {{ font-weight: 800; color: #111; background: #f0f0f0; }}
  .breakdown-table .totals-row td {{ border-top: 2px solid #ccc; border-bottom: none; }}

  @media (max-width: 700px) {{
    .card-body {{ flex-direction: column; }}
    .img-col {{ flex: unset; }}
    .answer-row {{ flex-direction: column; }}
    .summary-bar {{ flex-direction: column; align-items: center; }}
  }}
</style>
</head>
<body>
<h1>{escape(model_name)}</h1>
<p class="subtitle">3-Condition Comparison: Premise/Image effect on spatial reasoning</p>

<div class="summary-bar">
  {summary_chips}
</div>

{sections_html}

<script>
function toggleSection(id) {{
  const body = document.getElementById('body-' + id);
  const arrow = document.getElementById('arrow-' + id);
  body.classList.toggle('hidden');
  arrow.classList.toggle('collapsed');
}}
// Collapse all wrong sections by default for readability
document.addEventListener('DOMContentLoaded', function() {{
  ['cond1_wrong','cond2_wrong','cond3_wrong','cond1_correct','cond2_correct','cond3_correct'].forEach(id => {{
    const body = document.getElementById('body-' + id);
    const arrow = document.getElementById('arrow-' + id);
    if (body && arrow) {{
      body.classList.add('hidden');
      arrow.classList.add('collapsed');
    }}
  }});
}});
</script>
</body>
</html>"""
    return html


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cond1", required=True)
    parser.add_argument("--cond2", required=True)
    parser.add_argument("--cond3", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model_name", default=None)
    args = parser.parse_args()

    model_name = args.model_name
    if not model_name:
        model_name = os.path.basename(args.cond1).split("_cond")[0]

    cond_data = {
        "cond1": load_samples(args.cond1),
        "cond2": load_samples(args.cond2),
        "cond3": load_samples(args.cond3),
    }

    for k, v in cond_data.items():
        correct = sum(1 for s in v if s["is_correct"])
        print(f"  {k}: {len(v)} samples, {correct} correct ({correct/len(v):.1%})")

    html = render_html(model_name, cond_data)
    with open(args.output, "w") as f:
        f.write(html)
    print(f"  Saved: {args.output}")


if __name__ == "__main__":
    main()
