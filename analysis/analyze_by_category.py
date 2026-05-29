import json
import argparse
from collections import defaultdict

# 7개 대분류와 세부 task 매핑
TASK_CATEGORIES = {
    "Identity Matching": [
        "car_identity",
        "car_identity_quartet_imagefirst",
        "car_identity_quartet_interleaved",
        "car_identity_quartet_textfirst",
        "face_identity",
        "face_identity_quartet_imagefirst",
        "face_identity_quartet_interleaved",
        "face_identity_quartet_textfirst",
        "object_identity_imagefirst",
        "object_identity_interleaved",
        "object_identity_quartet_imagefirst",
        "object_identity_quartet_interleaved",
        "object_identity_quartet_textfirst",
        "object_identity_textfirst",
    ],
    "Object Relation Grounding": [
        "infinigen_spatial_relation_grounding_far_near",
        "infinigen_spatial_relation_grounding_left_right",
        "infinigen_spatial_relationship_front_behind",
    ],
    "Dynamic Rotation": [
        "car_rotation_classification",
        "face_rotation_classification_own_perspective",
        "face_rotation_classification_viewer_perspective",
        "object_rotation_classification_imagefirst",
        "object_rotation_classification_interleaved",
        "object_rotation_classification_textfirst",
    ],
    "Dynamic Translation": [
        "infinigen_spatial_relationship_dynamic_front_back",
        "infinigen_spatial_relationship_dynamic_left_right",
    ],
    "Canonical View Selection": [
        "car_canonical_view_selection_back",
        "car_canonical_view_selection_left",
        "car_canonical_view_selection_right",
        "face_canonical_view_selection_own_perspective_left",
        "face_canonical_view_selection_own_perspective_right",
        "face_canonical_view_selection_viewer_perspective_left",
        "face_canonical_view_selection_viewer_perspective_right",
        "object_canonical_view_selection_back",
        "object_canonical_view_selection_left",
        "object_canonical_view_selection_right",
    ],
    "Mental Rotation": [
        "object_mental_rotation",
    ],
    "Perspective Taking": [
        "infinigen_rotation_selection_back_full_occlusion",
        "infinigen_rotation_selection_back_no_occlusion",
        "infinigen_rotation_selection_back_partial_occlusion",
        "infinigen_rotation_selection_left_full_occlusion",
        "infinigen_rotation_selection_left_no_occlusion",
        "infinigen_rotation_selection_left_partial_occlusion",
        "infinigen_rotation_selection_right_full_occlusion",
        "infinigen_rotation_selection_right_no_occlusion",
        "infinigen_rotation_selection_right_partial_occlusion",
        "infinigen_spatial_relation_transformation_w_premise_back",
        "infinigen_spatial_relation_transformation_w_premise_left",
        "infinigen_spatial_relation_transformation_w_premise_right",
        "infinigen_spatial_relation_transformation_wo_premise_back",
        "infinigen_spatial_relation_transformation_wo_premise_left",
        "infinigen_spatial_relation_transformation_wo_premise_right",
    ],
    "Perspective Taking_scene_selection": [
        "infinigen_rotation_selection_back_full_occlusion",
        "infinigen_rotation_selection_back_no_occlusion",
        "infinigen_rotation_selection_back_partial_occlusion",
        "infinigen_rotation_selection_left_full_occlusion",
        "infinigen_rotation_selection_left_no_occlusion",
        "infinigen_rotation_selection_left_partial_occlusion",
        "infinigen_rotation_selection_right_full_occlusion",
        "infinigen_rotation_selection_right_no_occlusion",
        "infinigen_rotation_selection_right_partial_occlusion",
    ],
    "Perspective Taking_relation_transformation": [
        "infinigen_spatial_relation_transformation_w_premise_back",
        "infinigen_spatial_relation_transformation_w_premise_left",
        "infinigen_spatial_relation_transformation_w_premise_right",
        "infinigen_spatial_relation_transformation_wo_premise_back",
        "infinigen_spatial_relation_transformation_wo_premise_left",
        "infinigen_spatial_relation_transformation_wo_premise_right",
    ],
}

# 역매핑: task_type -> category
TASK_TO_CATEGORY = {}
for category, tasks in TASK_CATEGORIES.items():
    for task in tasks:
        TASK_TO_CATEGORY[task] = category


def analyze_results(result_file: str):
    """결과 파일을 읽고 7개 카테고리별 accuracy를 계산"""

    # 카테고리별 통계
    category_stats = defaultdict(lambda: {"total": 0, "correct": 0})

    # 첫 번째 줄은 요약 정보
    with open(result_file, 'r') as f:
        first_line = f.readline()
        summary = json.loads(first_line)

        model_name = summary.get("model_name", "Unknown")
        task_breakdown = summary.get("task_type_breakdown", {})

        # task_type_breakdown에서 카테고리별로 집계
        for task_type, stats in task_breakdown.items():
            category = TASK_TO_CATEGORY.get(task_type)
            if category:
                category_stats[category]["total"] += stats["total"]
                category_stats[category]["correct"] += stats["correct"]
            else:
                print(f"Warning: Unknown task type '{task_type}'")

    # 결과 출력
    print("=" * 70)
    print(f"Model: {model_name}")
    print("=" * 70)
    print(f"{'Category':<30} {'Correct':>10} {'Total':>10} {'Accuracy':>12}")
    print("-" * 70)

    total_correct = 0
    total_samples = 0

    # 카테고리 순서 고정
    category_order = [
        "Identity Matching",
        "Object Relation Grounding",
        "Dynamic Rotation",
        "Dynamic Translation",
        "Canonical View Selection",
        "Mental Rotation",
        "Perspective Taking",
    ]

    results = {}
    for category in category_order:
        stats = category_stats[category]
        if stats["total"] > 0:
            accuracy = stats["correct"] / stats["total"]
            results[category] = {
                "correct": stats["correct"],
                "total": stats["total"],
                "accuracy": accuracy
            }
            print(f"{category:<30} {stats['correct']:>10} {stats['total']:>10} {accuracy:>11.2%}")
            total_correct += stats["correct"]
            total_samples += stats["total"]

    print("-" * 70)
    overall_accuracy = total_correct / total_samples if total_samples > 0 else 0
    print(f"{'Overall':<30} {total_correct:>10} {total_samples:>10} {overall_accuracy:>11.2%}")
    print("=" * 70)

    return results, model_name


def main():
    parser = argparse.ArgumentParser(description="Analyze benchmark results by 7 categories")
    parser.add_argument("--result_file", type=str, required=True,
                       help="Path to the benchmark result JSONL file")
    parser.add_argument("--output_file", type=str, default=None,
                       help="Optional: Save results to JSON file")

    args = parser.parse_args()

    results, model_name = analyze_results(args.result_file)

    if args.output_file:
        output_data = {
            "model_name": model_name,
            "category_results": results
        }
        with open(args.output_file, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to: {args.output_file}")


if __name__ == "__main__":
    main()
