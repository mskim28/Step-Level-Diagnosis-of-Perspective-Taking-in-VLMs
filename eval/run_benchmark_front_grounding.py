"""
Front-View Grounding Benchmark + Rule-Based Transformation Accuracy.

This script runs two experiments at once:

  [Experiment A] Front-view grounding accuracy
      For each scene group, ask the VLM two front-view questions:
        - "Which object is to the LEFT?"   (lr grounding)
        - "Which object is CLOSER?"        (fn grounding)
      Measure how accurately the VLM answers these simpler, direct questions.

  [Experiment B] Rule-based transformation accuracy
      Using ONLY the VLM's grounding answers (not the VLM itself), apply the
      deterministic rotation-transformation rules to predict answers for all
      6 viewpoint-transformation questions.
      Measure accuracy of this "VLM grounding → rule engine" pipeline.

      If Experiment B accuracy >> baseline VLM accuracy on the same questions,
      this confirms the bottleneck is the TRANSFORMATION step, not grounding.
      If they are similar, the bottleneck is the GROUNDING step (or both).

Output
------
  {output_dir}/{model_name}_{output_suffix}_front_grounding.jsonl

  Line 1 : summary JSON  (grounding_accuracy, rule_based_accuracy, ...)
  Line 2+: per-GROUP result dicts

Usage
-----
  CUDA_VISIBLE_DEVICES=0 python eval/run_benchmark_front_grounding.py \\
      --model_path OpenGVLab/InternVL2_5-8B \\
      --tp 1 \\
      --test_file data/split_by_category/...without_premise.jsonl \\
      --output_dir results/grounding \\
      --output_suffix consistency_premise_image
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vl_benchmark_evaluator import VLBenchmarkEvaluator
from model_config import get_backend_type

from lmdeploy import GenerationConfig
from lmdeploy.vl import load_image
from lmdeploy.vl.constants import IMAGE_TOKEN


# ── Grounding prompt templates (same as SGP-v2 Step 1) ───────────────────────

LR_GROUNDING_TEMPLATE = (
    "{img_token}\n"
    "Look at this front view of a scene containing {objA} and {objB}. "
    "Which object appears on the left side of the image?\n"
    "A. {objA}\n"
    "B. {objB}\n"
    "Only answer with a single capital letter from (A, B)."
)

FN_GROUNDING_TEMPLATE = (
    "{img_token}\n"
    "Look at this front view of a scene containing {objA} and {objB}. "
    "Which object appears closer to the viewer?\n"
    "A. {objA}\n"
    "B. {objB}\n"
    "Only answer with a single capital letter from (A, B)."
)


# ── Rotation transformation rules (identical to consistency_repair.py) ────────
# State s = (sgn_dx, sgn_dz):  dx>0 → A is RIGHT;  dz<0 → A is CLOSER

ROTATIONS = {
    "front": lambda dx, dz: ( dx,  dz),   # identity — no rotation
    "back":  lambda dx, dz: (-dx, -dz),
    "left":  lambda dx, dz: (-dz,  dx),
    "right": lambda dx, dz: ( dz, -dx),
}


def state_implies_answer(state, viewpoint, relation):
    """Return 'A' or 'B' given a state, viewpoint, and relation."""
    dx, dz = state
    dx_r, dz_r = ROTATIONS[viewpoint](dx, dz)
    if relation == "left":
        return "A" if dx_r < 0 else "B"
    elif relation == "closer":
        return "A" if dz_r < 0 else "B"
    raise ValueError(f"Unknown relation: {relation}")


def display_name(name: str) -> str:
    return name.replace("_", " ")


def extract_answer(text: str) -> str:
    for pat in [r'<answer>\s*([AB])\s*</answer>', r'\b([AB])\b']:
        m = re.findall(pat, text, re.IGNORECASE)
        if m:
            return m[0].upper()
    return "UNKNOWN"


def extract_objects_from_problem(problem_text: str):
    """Parse object names from 'A. <obj>' / 'B. <obj>' in question text."""
    ma = re.search(r'^A\.\s*(.+?)\s*$', problem_text, re.MULTILINE)
    mb = re.search(r'^B\.\s*(.+?)\s*$', problem_text, re.MULTILINE)
    if ma and mb:
        return ma.group(1).strip(), mb.group(1).strip()
    return None, None


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_front_grounding(args):
    # ── Load & group test data ────────────────────────────────────────────────
    with open(args.test_file, encoding="utf-8") as f:
        test_entries = [json.loads(l) for l in f if l.strip()]

    groups = defaultdict(list)
    for entry in test_entries:
        gid = entry["metadata"]["group_id"]
        groups[gid].append(entry)

    print(f"Loaded {len(test_entries)} entries  /  {len(groups)} groups")

    # ── Init VLM ─────────────────────────────────────────────────────────────
    if args.backend is None:
        args.backend = get_backend_type(args.model_path)

    evaluator = VLBenchmarkEvaluator(
        model_path=args.model_path,
        base_image_path=args.base_image_path,
        tp=args.tp,
        backend=args.backend,
    )
    gen_config = GenerationConfig(top_p=1.0, temperature=0.0, max_new_tokens=64)
    model_name = args.model_path.split("/")[-1]

    # ── Per-group stats ───────────────────────────────────────────────────────
    all_group_results = []

    # Grounding accuracy
    lr_correct_total = fn_correct_total = 0
    lr_total = fn_total = 0

    # Rule-based transformation accuracy
    rule_correct = rule_total = 0

    for gid in sorted(groups.keys()):
        group_entries = groups[gid]
        first = group_entries[0]
        meta  = first["metadata"]

        # Object names from question text (v2 style); fallback to metadata
        objA_disp, objB_disp = extract_objects_from_problem(first["problem"])
        if objA_disp is None:
            objA_disp = display_name(meta.get("objectA", "objectA"))
            objB_disp = display_name(meta.get("objectB", "objectB"))

        image_path      = first["images"][0]
        full_image_path = os.path.join(args.base_image_path, image_path)
        images          = [load_image(full_image_path)]

        # GT front-view relations
        gt_lr_A = meta.get("lr_A_front", "")   # "left"  | "right"
        gt_fn_A = meta.get("fn_A_front", "")   # "closer"| "farther"

        # ── Step 1: VLM grounding ─────────────────────────────────────────────
        lr_prompt = LR_GROUNDING_TEMPLATE.format(
            img_token=IMAGE_TOKEN, objA=objA_disp, objB=objB_disp)
        lr_resp   = evaluator.pipe((lr_prompt, images), gen_config=gen_config)
        lr_text   = evaluator._extract_response_text(lr_resp)
        lr_answer = extract_answer(lr_text)     # "A" → objA is left

        fn_prompt = FN_GROUNDING_TEMPLATE.format(
            img_token=IMAGE_TOKEN, objA=objA_disp, objB=objB_disp)
        fn_resp   = evaluator.pipe((fn_prompt, images), gen_config=gen_config)
        fn_text   = evaluator._extract_response_text(fn_resp)
        fn_answer = extract_answer(fn_text)     # "A" → objA is closer

        # Grounding correctness
        lr_ok = (lr_answer == "A" and gt_lr_A == "left") or \
                (lr_answer == "B" and gt_lr_A == "right")
        fn_ok = (fn_answer == "A" and gt_fn_A == "closer") or \
                (fn_answer == "B" and gt_fn_A == "farther")

        lr_correct_total += int(lr_ok)
        fn_correct_total += int(fn_ok)
        lr_total += 1
        fn_total += 1

        # ── Step 2: Infer state from VLM grounding answers ────────────────────
        # sgn_dx: +1 if A is RIGHT, -1 if A is LEFT
        if lr_answer == "A":
            sgn_dx = -1 if gt_lr_A == "left" else +1   # follow VLM answer
            # but we need to follow *VLM* not GT:
            # VLM says "A" → VLM thinks A is to the LEFT → sgn_dx = -1
            sgn_dx = -1    # "A" means VLM thinks A is LEFT
        else:
            sgn_dx = +1    # "B" means VLM thinks A is RIGHT

        if fn_answer == "A":
            sgn_dz = -1    # "A" means VLM thinks A is CLOSER
        else:
            sgn_dz = +1    # "B" means VLM thinks A is FARTHER

        inferred_state = (sgn_dx, sgn_dz)

        # Apply transformation rules to predict answers for all 6 transformation Qs
        rule_preds = {}
        for entry in group_entries:
            m   = entry["metadata"]
            vp  = m.get("question_viewpoint", "")
            rel = m.get("question_relation",  "")
            if vp not in ROTATIONS or rel not in ("left", "closer"):
                continue
            rule_preds[(vp, rel)] = state_implies_answer(inferred_state, vp, rel)

        # Compare rule predictions to ground truth
        group_rule_correct = 0
        group_rule_total   = 0
        for entry in group_entries:
            m   = entry["metadata"]
            vp  = m.get("question_viewpoint", "")
            rel = m.get("question_relation",  "")
            gt  = entry["answer"]
            pred = rule_preds.get((vp, rel))
            if pred is not None:
                ok = (pred == gt)
                group_rule_correct += int(ok)
                group_rule_total   += 1
                rule_correct += int(ok)
                rule_total   += 1

        # ── Build per-group result ────────────────────────────────────────────
        gt_lr_answer = "A" if gt_lr_A == "left"   else "B"
        gt_fn_answer = "A" if gt_fn_A == "closer"  else "B"

        group_result = {
            "group_id":        gid,
            "image_path":      image_path,
            "objectA":         meta.get("objectA", ""),
            "objectB":         meta.get("objectB", ""),
            "objectA_display": objA_disp,
            "objectB_display": objB_disp,
            # Grounding: LR
            "lr_vlm_answer":   lr_answer,
            "lr_gt_answer":    gt_lr_answer,
            "lr_correct":      lr_ok,
            "lr_response_text": lr_text,
            # Grounding: FN
            "fn_vlm_answer":   fn_answer,
            "fn_gt_answer":    gt_fn_answer,
            "fn_correct":      fn_ok,
            "fn_response_text": fn_text,
            # Inferred state from VLM
            "inferred_state":  list(inferred_state),
            "gt_state":        [(-1 if gt_lr_A == "left" else +1),
                                 (-1 if gt_fn_A == "closer" else +1)],
            "state_correct":   (inferred_state == (
                                   -1 if gt_lr_A == "left" else +1,
                                   -1 if gt_fn_A == "closer" else +1)),
            # Rule-based transformation predictions
            "rule_preds": {f"{k[0]}_{k[1]}": v for k, v in rule_preds.items()},
            "rule_correct_count": group_rule_correct,
            "rule_total_count":   group_rule_total,
            "rule_accuracy":      group_rule_correct / group_rule_total
                                  if group_rule_total else 0.0,
        }
        all_group_results.append(group_result)

    # ── Summary ───────────────────────────────────────────────────────────────
    n_groups = len(all_group_results)
    state_correct = sum(1 for r in all_group_results if r["state_correct"])

    summary = {
        "model_name":         model_name,
        "test_file":          os.path.basename(args.test_file),
        "n_groups":           n_groups,
        # Grounding accuracy
        "lr_grounding_accuracy": round(lr_correct_total / lr_total, 4) if lr_total else 0,
        "fn_grounding_accuracy": round(fn_correct_total / fn_total, 4) if fn_total else 0,
        "grounding_accuracy_both": round(
            state_correct / n_groups, 4) if n_groups else 0,
        # Rule-based transformation accuracy
        "rule_based_accuracy": round(rule_correct / rule_total, 4) if rule_total else 0,
        "rule_correct":  rule_correct,
        "rule_total":    rule_total,
        # Raw counts
        "lr_correct": lr_correct_total,
        "fn_correct": fn_correct_total,
        "lr_total":   lr_total,
        "fn_total":   fn_total,
        "timestamp":  datetime.now().isoformat(),
    }

    # ── Save ─────────────────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(
        args.output_dir,
        f"{model_name}_{args.output_suffix}_front_grounding.jsonl",
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
        for r in all_group_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ── Print report ─────────────────────────────────────────────────────────
    print("=" * 65)
    print(f"  Front Grounding Report")
    print("=" * 65)
    print(f"  Model:                {model_name}")
    print(f"  Groups:               {n_groups}")
    print()
    print(f"  [Grounding accuracy]")
    print(f"  LR (left/right):      {summary['lr_grounding_accuracy']:.4f}  "
          f"({lr_correct_total}/{lr_total})")
    print(f"  FN (closer/farther):  {summary['fn_grounding_accuracy']:.4f}  "
          f"({fn_correct_total}/{fn_total})")
    print(f"  Both correct (state): {summary['grounding_accuracy_both']:.4f}  "
          f"({state_correct}/{n_groups})")
    print()
    print(f"  [Rule-based transformation accuracy]")
    print(f"  (VLM grounding → rules → 6 Qs)")
    print(f"  Rule-based accuracy:  {summary['rule_based_accuracy']:.4f}  "
          f"({rule_correct}/{rule_total})")
    print()
    print(f"  Output: {out_path}")
    print("=" * 65)

    return summary, out_path


def main():
    parser = argparse.ArgumentParser(
        description="VLM front-view grounding + rule-based transformation accuracy"
    )
    parser.add_argument("--model_path",   required=True)
    parser.add_argument("--tp",           type=int, default=1)
    parser.add_argument("--test_file",    required=True)
    parser.add_argument("--output_dir",   required=True)
    parser.add_argument("--output_suffix", default="grounding")
    parser.add_argument("--base_image_path",
                        default="/home/minseokim/project/SpinBench/data")
    parser.add_argument("--backend", default=None)
    args = parser.parse_args()
    run_front_grounding(args)


if __name__ == "__main__":
    main()
