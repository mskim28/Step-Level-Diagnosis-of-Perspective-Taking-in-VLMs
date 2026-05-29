"""
Accuracy breakdown comparison: with_premise vs without_premise (augmented)

Breakdowns:
  - 6 fine-grained : (viewpoint × relation)  back_closer, back_left, ...
  - 3 by viewpoint : back, left, right
  - 2 by relation  : left, closer
  - 1 overall

Usage:
    python eval/analyze_premise_comparison.py \
        --wpremise_dir  results/csr_0224_5_wpremise(aug) \
        --wopremise_dir results/csr_0224_6_wopremise(aug) \
        --output        results/premise_comparison.html
"""

import argparse
import json
import os
from collections import defaultdict

# ── config ────────────────────────────────────────────────────────────────────
MODELS = [
    "InternVL2_5-8B",
    "InternVL3-8B",
    "Qwen2.5-VL-7B-Instruct",
]
MODEL_LABELS = {
    "InternVL2_5-8B":            "InternVL2.5-8B",
    "InternVL3-8B":              "InternVL3-8B",
    "Qwen2.5-VL-7B-Instruct":   "Qwen2.5-VL-7B",
}
FILENAME_TEMPLATE = "{model}_consistency_premise_image_baseline.jsonl"

VIEWPOINTS = ["back", "left", "right"]
RELATIONS  = ["left", "closer"]

# column order for display
COLS_FINE      = [(v, r) for v in VIEWPOINTS for r in RELATIONS]   # 6 cols
COLS_VIEWPOINT = [(v, "*") for v in VIEWPOINTS]                     # 3 cols
COLS_RELATION  = [("*", r) for r in RELATIONS]                      # 2 cols
COLS_OVERALL   = [("*", "*")]                                        # 1 col


# ── data loading ──────────────────────────────────────────────────────────────

def load_results(folder: str, model: str):
    """Load per-sample results; return list of dicts with viewpoint/relation/correct."""
    path = os.path.join(folder, FILENAME_TEMPLATE.format(model=model))
    rows = []
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    for line in lines[1:]:           # skip summary
        d = json.loads(line)
        meta = d.get("original_entry", {}).get("metadata", {})
        vp  = meta.get("question_viewpoint", "")
        rel = meta.get("question_relation",  "")
        ok  = d.get("is_correct", False)
        rows.append({"viewpoint": vp, "relation": rel, "correct": ok})
    return rows


def compute_stats(rows):
    """
    Returns dict keyed by (viewpoint, relation) with (correct, total).
    Also includes aggregated keys:
      (vp, "*")  — all relations for that viewpoint
      ("*", rel) — all viewpoints for that relation
      ("*", "*") — overall
    """
    buckets = defaultdict(lambda: [0, 0])   # [correct, total]

    for r in rows:
        vp, rel, ok = r["viewpoint"], r["relation"], r["correct"]
        # fine-grained
        buckets[(vp, rel)][0] += ok
        buckets[(vp, rel)][1] += 1
        # by viewpoint
        buckets[(vp, "*")][0] += ok
        buckets[(vp, "*")][1] += 1
        # by relation
        buckets[("*", rel)][0] += ok
        buckets[("*", rel)][1] += 1
        # overall
        buckets[("*", "*")][0] += ok
        buckets[("*", "*")][1] += 1

    return {k: (v[0], v[1], v[0]/v[1] if v[1] else 0.0)
            for k, v in buckets.items()}   # → (correct, total, acc)


# ── HTML generation ───────────────────────────────────────────────────────────

def acc_color(acc: float) -> str:
    """Map accuracy 0-1 to a green-white-red background color."""
    # red at 0.33, white at 0.5, green at 0.75+
    if acc < 0.5:
        t = max(0.0, (acc - 0.33) / 0.17)      # 0→1 from 33%→50%
        r = 255
        g = int(t * 200)
        b = int(t * 200)
    else:
        t = min(1.0, (acc - 0.5) / 0.25)       # 0→1 from 50%→75%
        r = int((1-t) * 255)
        g = int(180 + t * 55)
        b = int((1-t) * 200)
    return f"rgb({r},{g},{b})"


def delta_color(delta: float) -> str:
    """Blue for positive delta, red for negative."""
    if delta > 0:
        intensity = min(1.0, delta / 0.3)
        g = int(160 + intensity * 80)
        return f"rgb(100,{g},100)"
    else:
        intensity = min(1.0, abs(delta) / 0.3)
        r = int(200 + intensity * 55)
        return f"rgb({r},100,100)"


def fmt(acc: float, correct: int, total: int) -> str:
    return f"{acc*100:.1f}%<br><small>({correct}/{total})</small>"


def build_html(wp_data, wop_data):
    """
    wp_data  : {model: stats_dict}
    wop_data : {model: stats_dict}
    """

    ALL_COLS = COLS_FINE + COLS_VIEWPOINT + COLS_RELATION + COLS_OVERALL

    col_labels = {
        ("back",  "closer"): "Back<br>Closer",
        ("back",  "left"):   "Back<br>Left",
        ("left",  "closer"): "Left<br>Closer",
        ("left",  "left"):   "Left<br>Left",
        ("right", "closer"): "Right<br>Closer",
        ("right", "left"):   "Right<br>Left",
        ("back",  "*"):      "Back<br>(all)",
        ("left",  "*"):      "Left<br>(all)",
        ("right", "*"):      "Right<br>(all)",
        ("*",     "left"):   "All<br>Left-Q",
        ("*",     "closer"): "All<br>Closer-Q",
        ("*",     "*"):      "Overall",
    }

    # ── Gather Chart.js data ──────────────────────────────────────────────────
    # For grouped bar chart: one group per model, bars = (w_premise, wo_premise) overall
    overall_wp  = [wp_data[m][("*","*")][2]  * 100 for m in MODELS]
    overall_wop = [wop_data[m][("*","*")][2] * 100 for m in MODELS]

    # Viewpoint breakdown (avg across models)
    def avg_col(data, col):
        vals = [data[m].get(col, (0,0,0))[2]*100 for m in MODELS]
        return [round(v,1) for v in vals]

    # Per-model breakdown charts data
    chart_data = {}
    for m in MODELS:
        chart_data[m] = {
            "labels": [col_labels[c].replace("<br>", " ") for c in ALL_COLS],
            "wp":  [round(wp_data[m].get(c,(0,0,0))[2]*100, 1) for c in ALL_COLS],
            "wop": [round(wop_data[m].get(c,(0,0,0))[2]*100, 1) for c in ALL_COLS],
        }

    import json as _json
    chart_data_json = _json.dumps(chart_data)
    models_json     = _json.dumps(MODELS)
    model_labels_json = _json.dumps({m: MODEL_LABELS[m] for m in MODELS})
    overall_wp_json  = _json.dumps(overall_wp)
    overall_wop_json = _json.dumps(overall_wop)

    # ── Build main comparison table rows ─────────────────────────────────────
    def table_rows(data, cond_label, row_bg):
        html = ""
        for m in MODELS:
            stats = data[m]
            label = MODEL_LABELS[m]
            html += f'<tr style="background:{row_bg}">'
            if m == MODELS[0]:
                html += f'<td rowspan="{len(MODELS)}" class="cond-cell">{cond_label}</td>'
            html += f'<td class="model-cell">{label}</td>'
            for col in ALL_COLS:
                c, t, acc = stats.get(col, (0, 0, 0.0))
                bg = acc_color(acc)
                html += f'<td style="background:{bg};text-align:center">{fmt(acc,c,t)}</td>'
            html += "</tr>\n"
        return html

    def delta_rows():
        html = ""
        for m in MODELS:
            label = MODEL_LABELS[m]
            html += '<tr style="background:#f5f5f5">'
            if m == MODELS[0]:
                html += f'<td rowspan="{len(MODELS)}" class="cond-cell" style="background:#e8e8e8">Δ (w − wo)</td>'
            html += f'<td class="model-cell">{label}</td>'
            for col in ALL_COLS:
                w_acc  = wp_data[m].get(col, (0,0,0.0))[2]
                wo_acc = wop_data[m].get(col, (0,0,0.0))[2]
                delta  = w_acc - wo_acc
                bg     = delta_color(delta)
                sign   = "+" if delta >= 0 else ""
                html  += f'<td style="background:{bg};text-align:center;font-weight:bold">{sign}{delta*100:.1f}%</td>'
            html += "</tr>\n"
        return html

    # ── Column header spans ───────────────────────────────────────────────────
    group_headers = (
        f'<th colspan="{len(COLS_FINE)}" style="background:#4a90d9;color:#fff">Fine-grained (viewpoint × relation)</th>'
        f'<th colspan="{len(COLS_VIEWPOINT)}" style="background:#e67e22;color:#fff">By Viewpoint</th>'
        f'<th colspan="{len(COLS_RELATION)}" style="background:#27ae60;color:#fff">By Relation</th>'
        f'<th colspan="{len(COLS_OVERALL)}" style="background:#8e44ad;color:#fff">Overall</th>'
    )
    col_headers = "".join(
        f'<th style="font-size:12px;padding:6px 4px;white-space:nowrap">{col_labels[c]}</th>'
        for c in ALL_COLS
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Premise Comparison — SpinBench</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; padding: 20px;
          background: #f9f9f9; color: #222; }}
  h1   {{ color: #2c3e50; border-bottom: 3px solid #4a90d9; padding-bottom: 8px; }}
  h2   {{ color: #34495e; margin-top: 40px; }}
  h3   {{ color: #555; }}

  .summary-box {{
    display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 30px;
  }}
  .card {{
    background: #fff; border-radius: 10px; padding: 16px 22px;
    box-shadow: 0 2px 8px rgba(0,0,0,.12); min-width: 160px;
    text-align: center;
  }}
  .card .val {{ font-size: 2em; font-weight: bold; }}
  .card .lbl {{ font-size: .85em; color: #888; margin-top: 4px; }}

  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ border: 1px solid #ccc; padding: 7px 6px; }}
  th {{ background: #ecf0f1; }}

  .cond-cell  {{
    font-weight: bold; writing-mode: vertical-rl;
    text-orientation: mixed; text-align: center;
    min-width: 60px; background: #dce8f9;
    font-size: 13px;
  }}
  .model-cell {{ font-weight: bold; white-space: nowrap; min-width: 100px; }}

  small {{ color: #666; font-size: 11px; }}

  .chart-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr));
    gap: 24px; margin-top: 20px;
  }}
  .chart-box {{
    background: #fff; border-radius: 10px; padding: 16px;
    box-shadow: 0 2px 8px rgba(0,0,0,.1);
  }}
  canvas {{ max-height: 320px; }}

  .legend {{ display:flex; gap:20px; align-items:center; margin-bottom:10px; font-size:13px; }}
  .legend-dot {{ width:14px;height:14px;border-radius:50%;display:inline-block; }}
  .note {{ font-size:12px; color:#888; margin-top:6px; }}
</style>
</head>
<body>
<h1>Premise Comparison: <em>with_premise</em> vs <em>without_premise</em></h1>
<p style="color:#555">
  Augmented dataset (888 samples / model = 6 task types × 148 each).<br>
  <b>w_premise</b>: one relevant spatial axis provided in question text &nbsp;|&nbsp;
  <b>wo_premise</b>: no spatial cue given (model must extract from image)
</p>

<!-- ── Overall summary cards ───────────────────────────────────────────── -->
<div class="summary-box" id="summary-cards"></div>

<!-- ── Overall comparison bar chart ──────────────────────────────────────── -->
<h2>Overall Accuracy — All Models</h2>
<div style="max-width:600px;background:#fff;border-radius:10px;padding:20px;
            box-shadow:0 2px 8px rgba(0,0,0,.1)">
  <canvas id="overallChart"></canvas>
</div>

<!-- ── Main breakdown table ──────────────────────────────────────────────── -->
<h2>Full Accuracy Breakdown Table</h2>
<div style="overflow-x:auto">
<table>
  <thead>
    <tr>
      <th rowspan="2">Condition</th>
      <th rowspan="2">Model</th>
      {group_headers}
    </tr>
    <tr>
      {col_headers}
    </tr>
  </thead>
  <tbody>
    {table_rows(wp_data,  "w_premise",  "#eaf4ff")}
    {table_rows(wop_data, "wo_premise", "#fff9ee")}
    {delta_rows()}
  </tbody>
</table>
</div>
<p class="note">
  Cell format: ACC%<br>(correct/total).
  Color: <span style="background:rgb(255,200,200);padding:0 6px">red ≈ chance (≤50%)</span>
  → <span style="background:rgb(200,255,200);padding:0 6px">green (≥75%)</span>.
  Δ row: <span style="background:rgb(100,240,100);padding:0 6px">green = w_premise better</span>
  / <span style="background:rgb(255,100,100);color:#fff;padding:0 6px">red = wo_premise better</span>.
</p>

<!-- ── Per-model detailed charts ─────────────────────────────────────────── -->
<h2>Per-Model Breakdown Charts</h2>
<div class="chart-grid" id="modelCharts"></div>

<script>
const MODELS        = {models_json};
const MODEL_LABELS  = {model_labels_json};
const chartData     = {chart_data_json};
const overallWP     = {overall_wp_json};
const overallWOP    = {overall_wop_json};

// ── Summary cards ────────────────────────────────────────────────────────────
const cardsEl = document.getElementById('summary-cards');
MODELS.forEach((m, i) => {{
  const wp  = overallWP[i].toFixed(1);
  const wop = overallWOP[i].toFixed(1);
  const delta = (overallWP[i] - overallWOP[i]).toFixed(1);
  const sign  = delta >= 0 ? '+' : '';
  cardsEl.innerHTML += `
    <div class="card">
      <div class="val" style="color:#2980b9">${{wp}}%</div>
      <div class="lbl">w_premise<br>${{MODEL_LABELS[m]}}</div>
    </div>
    <div class="card">
      <div class="val" style="color:#e67e22">${{wop}}%</div>
      <div class="lbl">wo_premise<br>${{MODEL_LABELS[m]}}</div>
    </div>
    <div class="card">
      <div class="val" style="color:${{delta >= 0 ? '#27ae60' : '#c0392b'}}">${{sign}}${{delta}}%</div>
      <div class="lbl">Δ (w − wo)<br>${{MODEL_LABELS[m]}}</div>
    </div>`;
}});

// ── Overall grouped bar chart ─────────────────────────────────────────────────
new Chart(document.getElementById('overallChart'), {{
  type: 'bar',
  data: {{
    labels: MODELS.map(m => MODEL_LABELS[m]),
    datasets: [
      {{
        label: 'w_premise',
        data: overallWP,
        backgroundColor: 'rgba(52,152,219,.8)',
        borderColor: '#2980b9', borderWidth: 1,
      }},
      {{
        label: 'wo_premise',
        data: overallWOP,
        backgroundColor: 'rgba(230,126,34,.8)',
        borderColor: '#d35400', borderWidth: 1,
      }},
    ]
  }},
  options: {{
    responsive: true,
    plugins: {{
      legend: {{ position: 'top' }},
      tooltip: {{ callbacks: {{ label: ctx => ` ${{ctx.dataset.label}}: ${{ctx.parsed.y.toFixed(1)}}%` }} }}
    }},
    scales: {{
      y: {{
        min: 0, max: 100,
        ticks: {{ callback: v => v + '%' }},
        title: {{ display: true, text: 'Accuracy (%)' }}
      }}
    }}
  }}
}});

// ── Per-model detailed charts ─────────────────────────────────────────────────
const gridEl = document.getElementById('modelCharts');

MODELS.forEach(m => {{
  const d = chartData[m];
  const div = document.createElement('div');
  div.className = 'chart-box';
  div.innerHTML = `<h3>${{MODEL_LABELS[m]}}</h3><canvas id="chart_${{m}}"></canvas>`;
  gridEl.appendChild(div);

  // color per column group
  const bgWP = d.labels.map((_, i) => {{
    if (i < 6)  return 'rgba(52,152,219,.75)';
    if (i < 9)  return 'rgba(39,174,96,.75)';
    if (i < 11) return 'rgba(155,89,182,.75)';
    return 'rgba(41,128,185,.9)';
  }});
  const bgWOP = d.labels.map((_, i) => {{
    if (i < 6)  return 'rgba(230,126,34,.75)';
    if (i < 9)  return 'rgba(192,57,43,.75)';
    if (i < 11) return 'rgba(211,84,0,.75)';
    return 'rgba(230,126,34,.9)';
  }});

  new Chart(document.getElementById(`chart_${{m}}`), {{
    type: 'bar',
    data: {{
      labels: d.labels,
      datasets: [
        {{ label: 'w_premise',  data: d.wp,  backgroundColor: bgWP,  borderWidth: 0 }},
        {{ label: 'wo_premise', data: d.wop, backgroundColor: bgWOP, borderWidth: 0 }},
      ]
    }},
    options: {{
      responsive: true,
      plugins: {{
        legend: {{ position: 'top' }},
        tooltip: {{ callbacks: {{ label: ctx => ` ${{ctx.dataset.label}}: ${{ctx.parsed.y.toFixed(1)}}%` }} }}
      }},
      scales: {{
        y: {{
          min: 0, max: 100,
          ticks: {{ callback: v => v + '%' }},
          title: {{ display: true, text: 'Accuracy (%)' }}
        }},
        x: {{ ticks: {{ font: {{ size: 11 }} }} }}
      }}
    }}
  }});
}});
</script>

</body>
</html>"""

    return html


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wpremise_dir",  required=True)
    parser.add_argument("--wopremise_dir", required=True)
    parser.add_argument("--output",        default="results/premise_comparison.html")
    args = parser.parse_args()

    print("Loading data...")
    wp_data  = {}
    wop_data = {}

    for m in MODELS:
        rows_wp  = load_results(args.wpremise_dir,  m)
        rows_wop = load_results(args.wopremise_dir, m)
        wp_data[m]  = compute_stats(rows_wp)
        wop_data[m] = compute_stats(rows_wop)

        stats_wp  = wp_data[m][("*","*")]
        stats_wop = wop_data[m][("*","*")]
        print(f"  {m:40s}  w_premise={stats_wp[2]*100:.1f}%  wo_premise={stats_wop[2]*100:.1f}%  Δ={( stats_wp[2]-stats_wop[2])*100:+.1f}%")

    print("\nGenerating HTML...")
    html = build_html(wp_data, wop_data)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Saved → {args.output}")


if __name__ == "__main__":
    main()
