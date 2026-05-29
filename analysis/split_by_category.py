import json
import argparse
import os
from collections import defaultdict

# 7개 대분류와 세부 task 매핑
TASK_CATEGORIES = {
    "identity_matching": [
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
    "object_relation_grounding": [
        "infinigen_spatial_relation_grounding_far_near",
        "infinigen_spatial_relation_grounding_left_right",
        "infinigen_spatial_relationship_front_behind",
    ],
    "dynamic_rotation": [
        "car_rotation_classification",
        "face_rotation_classification_own_perspective",
        "face_rotation_classification_viewer_perspective",
        "object_rotation_classification_imagefirst",
        "object_rotation_classification_interleaved",
        "object_rotation_classification_textfirst",
    ],
    "dynamic_translation": [
        "infinigen_spatial_relationship_dynamic_front_back",
        "infinigen_spatial_relationship_dynamic_left_right",
    ],
    "canonical_view_selection": [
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
    "mental_rotation": [
        "object_mental_rotation",
    ],
    "perspective_taking": [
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
    # "Perspective Taking_scene_selection": [
    #     "infinigen_rotation_selection_back_full_occlusion",
    #     "infinigen_rotation_selection_back_no_occlusion",
    #     "infinigen_rotation_selection_back_partial_occlusion",
    #     "infinigen_rotation_selection_left_full_occlusion",
    #     "infinigen_rotation_selection_left_no_occlusion",
    #     "infinigen_rotation_selection_left_partial_occlusion",
    #     "infinigen_rotation_selection_right_full_occlusion",
    #     "infinigen_rotation_selection_right_no_occlusion",
    #     "infinigen_rotation_selection_right_partial_occlusion",
    # ],
    # "Perspective Taking_relation_transformation": [
    #     "infinigen_spatial_relation_transformation_w_premise_back",
    #     "infinigen_spatial_relation_transformation_w_premise_left",
    #     "infinigen_spatial_relation_transformation_w_premise_right",
    #     "infinigen_spatial_relation_transformation_wo_premise_back",
    #     "infinigen_spatial_relation_transformation_wo_premise_left",
    #     "infinigen_spatial_relation_transformation_wo_premise_right",
    # ],
}

# 역매핑: task_type -> category
TASK_TO_CATEGORY = {}
for category, tasks in TASK_CATEGORIES.items():
    for task in tasks:
        TASK_TO_CATEGORY[task] = category


def split_jsonl_by_category(input_file: str, output_dir: str):
    """JSONL 파일을 7개 카테고리로 분류하여 저장"""

    # 카테고리별 데이터 저장
    category_data = defaultdict(list)
    unknown_tasks = set()

    # 파일 읽기
    with open(input_file, 'r') as f:
        for line in f:
            entry = json.loads(line.strip())
            task_type = entry.get("metadata", {}).get("task_type", "")

            category = TASK_TO_CATEGORY.get(task_type)
            if category:
                category_data[category].append(entry)
            else:
                unknown_tasks.add(task_type)

    # 출력 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)

    # 카테고리별 파일 저장
    print("=" * 60)
    print(f"Input file: {input_file}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)
    print(f"{'Category':<30} {'Count':>10}")
    print("-" * 60)

    total = 0
    for category in TASK_CATEGORIES.keys():
        data = category_data[category]
        count = len(data)
        total += count

        output_file = os.path.join(output_dir, f"{category}.jsonl")
        with open(output_file, 'w') as f:
            for entry in data:
                f.write(json.dumps(entry) + '\n')

        print(f"{category:<30} {count:>10}")

    print("-" * 60)
    print(f"{'Total':<30} {total:>10}")
    print("=" * 60)

    if unknown_tasks:
        print(f"\nWarning: Unknown task types found: {unknown_tasks}")

    print(f"\nGenerated {len(TASK_CATEGORIES)} files in {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Split JSONL file into 7 category files")
    parser.add_argument("--input_file", type=str, required=True,
                       help="Path to input JSONL file (e.g., test_small.jsonl)")
    parser.add_argument("--output_dir", type=str, default="data/split_by_category",
                       help="Output directory for category files")

    args = parser.parse_args()
    split_jsonl_by_category(args.input_file, args.output_dir)


if __name__ == "__main__":
    main()
