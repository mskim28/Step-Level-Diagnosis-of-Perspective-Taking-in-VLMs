import json
import os
import re
from typing import List, Dict, Any
from tqdm import tqdm
from datetime import datetime
import base64
from openai import OpenAI
from PIL import Image
import io

from lmdeploy import pipeline, GenerationConfig, TurbomindEngineConfig
from lmdeploy.vl import load_image
from lmdeploy.vl.constants import IMAGE_TOKEN


REASONING_PROMPT = (
    "\nDo NOT answer with just a letter. Instead, think step by step:\n"
    "Step 1: Identify only the two objects mentioned in the question (A and B) and their spatial positions from the given viewpoint.\n"
    "Step 2: Reason about how the viewpoint change affects the spatial relationships.\n"
    "Step 3: State your conclusion about the new spatial relationship.\n\n"

    "After completing your reasoning, output the following JSON block.\n"
    "The 'identified_objects' list MUST contain EVERY object you listed in Step 1.\n"
    "Do NOT omit any object. Do NOT add new objects.\n\n"

    "===JSON===\n"
    "{\n"
    '  "identified_objects": []\n'
    "}\n"
    "===END_JSON===\n\n"

    "Only output reasoning text followed by the JSON block.\n"
    "Do NOT output the final answer letter.\n"
    # "Provide your detailed step-by-step reasoning only. Do NOT output a final answer letter.\n"

)

# REASONING_PROMPT = (
#     "\nDo NOT answer with just a letter. Think step by step.\n\n"
#     "Step 1: Identify the objects and their spatial positions from the given viewpoint.\n"
#     # "Identify the objects visible in the image.\n"
#     # "For each identified object, extract its spatial relationship relative to the viewer in the FRONT view using ONLY the following four relations:\n"
#     # "- left\n"
#     # "- right\n"
#     # "- closer\n"
#     # "- farther\n"
#     # "Do NOT introduce any other spatial terms.\n\n"
#     "Step 2: Viewpoint Transformation\n"
#     "Now imagine that the viewer relocates to the new viewpoint specified in the question.\n"
#     "From that position, recompute the left/right and closer/farther relations among the identified objects.\n"
#     # "Based ONLY on the relations extracted in Step 1, determine how each identified object's spatial relations change under this viewpoint transformation.\n"
#     # "Update the left/right and closer/farther relations of objects accordingly.\n\n"
#     "Step 3: Question-Specific Reasoning\n"
#     "Using the transformed spatial relations from Step 2, determine the spatial relationship between the objects mentioned in the question.\n"
#     "Explain your reasoning clearly.\n\n"
#     "After completing your reasoning, output the following JSON block:\n\n"
#     "===JSON===\n"
#     "{\n"
#     '  "identified_objects": [],\n'
#     "}\n"
#     "===END_JSON===\n\n"
#     "Only output reasoning text followed by the JSON block.\n"
#     "Do NOT output the final answer letter.\n"

# )

# REASONING_PROMPT = (
#     "\nDo NOT answer with just a letter. Think step by step.\n\n"

#     "Step 1: Identify all objects visible in the image and describe their spatial positions from the given (front) viewpoint.\n"
#     "For each object, specify its left/right and closer/farther relation.\n"
#     "List every object you identify explicitly.\n\n"

#     "Step 2: Viewpoint Transformation\n"
#     "Now imagine that the viewer relocates to the new viewpoint specified in the question.\n"
#     "From that position, recompute the left/right and closer/farther relations among ALL objects identified in Step 1.\n\n"

#     "Step 3: Question-Specific Reasoning\n"
#     "Using the transformed spatial relations from Step 2, determine the spatial relationship between the objects mentioned in the question.\n"
#     "Explain your reasoning clearly.\n\n"

#     "After completing your reasoning, output the following JSON block.\n"
#     "The 'identified_objects' list MUST contain EVERY object you listed in Step 1.\n"
#     "Do NOT omit any object. Do NOT add new objects.\n\n"

#     "===JSON===\n"
#     "{\n"
#     '  "identified_objects": []\n'
#     "}\n"
#     "===END_JSON===\n\n"

#     "Only output reasoning text followed by the JSON block.\n"
#     "Do NOT output the final answer letter.\n"
# )

# REASONING_PROMPT = (
#     "Do NOT answer with just a letter. Instead, think step by step.\n"
#     "Step 1: From the given front-view image, identify only the two objects mentioned in the question (A and B). Describe their relative spatial relationship from the viewer’s current front viewpoint (e.g., which one is closer/farther, left/right).\n"
#     "Step 2: Viewpoint Transformation and Rule Application.\n"
#         "First, identify which viewer relocation is specified in the question: (A) the viewer moves 90° to the LEFT around the scene, (B) the viewer moves 90° to the RIGHT around the scene, or (C) the viewer moves 180° around the scene.\n"
#         "This relocation refers to the viewer physically moving around a fixed scene, not rotating the image.\n"
#         "Next, determine which spatial relation the question asks you to evaluate after the relocation: LEFT vs RIGHT position, or CLOSER vs FARTHER from the viewer.\n"
#         "Explicitly state which rule (A1, A2, B1, B2, C1, or C2) you are applying before using it.\n"
#         "\n"
#         "Rule A1 (Viewer moves 90° LEFT; Front CLOSER/FARTHER → New LEFT/RIGHT mapping):\n"
#         "The object that is CLOSER in the front view becomes positioned toward the viewer’s RIGHT side in the new left-90° view.\n"
#         "The object that is FARTHER in the front view becomes positioned toward the viewer’s LEFT side in the new left-90° view.\n"
#         "\n"
#         "Rule A2 (Viewer moves 90° LEFT; Front LEFT/RIGHT → New CLOSER/FARTHER mapping):\n"
#         "The object that is on the LEFT in the front view becomes relatively CLOSER in the new left-90° view.\n"
#         "The object that is on the RIGHT in the front view becomes relatively FARTHER in the new left-90° view.\n"
#         "\n"
#         "Rule B1 (Viewer moves 90° RIGHT; Front CLOSER/FARTHER → New LEFT/RIGHT mapping):\n"
#         "The object that is CLOSER in the front view becomes positioned toward the viewer’s LEFT side in the new right-90° view.\n"
#         "The object that is FARTHER in the front view becomes positioned toward the viewer’s RIGHT side in the new right-90° view.\n"
#         "\n"
#         "Rule B2 (Viewer moves 90° RIGHT; Front LEFT/RIGHT → New CLOSER/FARTHER mapping):\n"
#         "The object that is on the LEFT in the front view becomes relatively FARTHER in the new right-90° view.\n"
#         "The object that is on the RIGHT in the front view becomes relatively CLOSER in the new right-90° view.\n"
#         "\n"
#         "Rule C1 (Viewer moves 180°; Front LEFT/RIGHT → New LEFT/RIGHT mapping):\n"
#         "LEFT and RIGHT swap.\n"
#         "The object on the LEFT in the front view becomes on the RIGHT in the 180° view, and the object on the RIGHT becomes on the LEFT.\n"
#         "\n"
#         "Rule C2 (Viewer moves 180°; Front CLOSER/FARTHER → New CLOSER/FARTHER mapping):\n"
#         "CLOSER and FARTHER swap.\n"
#         "The object that is CLOSER in the front view becomes FARTHER in the 180° view.\n"
#         "The object that is FARTHER in the front view becomes CLOSER in the 180° view.\n"
#     "Step 2: Determine which viewpoint transformation is specified in the question:\n"
#         " the viewer moves 180° around the scene,\n"
#         " the viewer moves 90° to the left around the scene,\n"
#         "or the viewer moves 90° to the right around the scene.\n"
#     "Note that this transformation refers to the viewer physically relocating around the fixed scene (not rotating the image).\n "
#     "Explain how the spatial relationship identified in Step 1 changes under this specific viewer relocation. Describe how the positions of A and B update from the new viewpoint.\n"
#     "Step 3: Based on the updated spatial relationship after the viewpoint transformation, determine which object (A or B) satisfies the positional condition asked in the question. Clearly state which object is correct.\n"
#     "Provide your detailed step-by-step reasoning only. Do NOT output a final answer letter.\n"
# )

# REASONING_PROMPT = (
#     "Do NOT answer with just a letter. Think step by step.\n"
#     "\n"
#     "Step 1 (Extract only A and B from the FRONT view):\n"
#     "Identify only the two candidate objects in the question (A and B). "
#     "From the front view, state BOTH relations if available: "
#     "(i) LEFT vs RIGHT, and (ii) CLOSER vs FARTHER to the viewer.\n"
#     "\n"
#     "Step 2 (Select the required transformation and APPLY EXACTLY ONE RULE):\n"
#     "You MUST fill the following 3 lines before reasoning further:\n"
#     "Relocation = {L90 | R90 | ROT180}\n"
#     "QueryType = {LEFT_OF | CLOSER_TO_VIEWER}\n"
#     "RuleID = {L90_LEFT_OF | L90_CLOSER | R90_LEFT_OF | R90_CLOSER | ROT180_LEFT_OF | ROT180_CLOSER}\n"
#     "If any of these 3 lines are missing, the solution is invalid.\n"
#     "\n"
#     "How to set Relocation:\n"
#     "- If the question says the viewer moves 90° to the LEFT around the scene, Relocation = L90.\n"
#     "- If the question says the viewer moves 90° to the RIGHT around the scene, Relocation = R90.\n"
#     "- If the question says the viewer moves 180° around the scene, Relocation = ROT180.\n"
#     "This is viewer relocation around a fixed scene (NOT rotating the image).\n"
#     "\n"
#     "How to set QueryType:\n"
#     "- If the question asks which object is on the LEFT (in the new view), QueryType = LEFT_OF.\n"
#     "- If the question asks which object is CLOSER (in the new view), QueryType = CLOSER_TO_VIEWER.\n"
#     "\n"
#     "Rule mapping (choose EXACTLY ONE RuleID that matches BOTH Relocation and QueryType):\n"
#     "\n"
#     "RuleID = ROT180_LEFT_OF:\n"
#     "- LEFT and RIGHT swap after a 180° relocation.\n"
#     "\n"
#     "RuleID = ROT180_CLOSER:\n"
#     "- CLOSER and FARTHER swap after a 180° relocation.\n"
#     "\n"
#     "RuleID = L90_LEFT_OF:\n"
#     "- After L90 relocation: an object that was CLOSER in the front view becomes on the RIGHT side in the new view; "
#     "an object that was FARTHER becomes on the LEFT side in the new view.\n"
#     "\n"
#     "RuleID = L90_CLOSER:\n"
#     "- After L90 relocation: an object that was on the LEFT in the front view becomes relatively CLOSER in the new view; "
#     "an object that was on the RIGHT becomes relatively FARTHER.\n"
#     "\n"
#     "RuleID = R90_LEFT_OF:\n"
#     "- After R90 relocation: an object that was CLOSER in the front view becomes on the LEFT side in the new view; "
#     "an object that was FARTHER becomes on the RIGHT side in the new view.\n"
#     "\n"
#     "RuleID = R90_CLOSER:\n"
#     "- After R90 relocation: an object that was on the LEFT in the front view becomes relatively FARTHER in the new view; "
#     "an object that was on the RIGHT becomes relatively CLOSER.\n"
#     "\n"
#     "Now APPLY the chosen rule to update ONLY the relation requested by QueryType.\n"
#     "Do not invent other rules. Do not skip rule application.\n"
#     "\n"
#     "Step 3 (Choose A or B):\n"
#     "Using the updated relation from Step 2, select which candidate (A or B) satisfies the question.\n"
#     "Provide step-by-step reasoning only. Do NOT output a final answer letter.\n"
# )

#rule 3
# REASONING_PROMPT = (
#     "Do NOT answer with just a letter. Think step by step.\n"
#     "\n"
#     "Step 1 (Extract front-view relations from the QUESTION text):\n"
#     "Identify the two candidate objects (A and B) mentioned in the question.\n"
#     "From the front-view description provided in the question (e.g., "
#     "'As X is on the left and Y is on the right in the given front view' or "
#     "'As X is closer and Y is farther from the viewer in the given front view'), "
#     "explicitly extract the stated spatial relationship between the two objects.\n"
#     "Do NOT infer new relations from the image. Use ONLY the front-view relation given in the question text.\n"
#     "\n"
#     "Step 2 (Select transformation and APPLY EXACTLY ONE rule):\n"
#     "You MUST first fill in these three lines before continuing:\n"
#     "Relocation = {L90 | R90 | ROT180}\n"
#     "QueryType = {LEFT_OF | CLOSER_TO_VIEWER}\n"
#     "RuleID = {L90_LEFT_OF | L90_CLOSER | R90_LEFT_OF | R90_CLOSER | ROT180_LEFT_OF | ROT180_CLOSER}\n"
#     "If any of these are missing, the solution is invalid.\n"
#     "\n"
#     "Relocation setting:\n"
#     "- 'moves 90° to the left around the scene' → Relocation = L90\n"
#     "- 'moves 90° to the right around the scene' → Relocation = R90\n"
#     "- 'moves 180° around the scene' → Relocation = ROT180\n"
#     "This refers to viewer relocation around a fixed scene (NOT rotating the image).\n"
#     "\n"
#     "QueryType setting:\n"
#     "- If the question asks which object appears on the LEFT in the new view → QueryType = LEFT_OF\n"
#     "- If the question asks which object appears CLOSER in the new view → QueryType = CLOSER_TO_VIEWER\n"
#     "\n"
#     "Rule mapping (choose EXACTLY ONE RuleID consistent with both Relocation and QueryType):\n"
#     "\n"
#     "ROT180_LEFT_OF:\n"
#     "- LEFT and RIGHT swap after 180° relocation.\n"
#     "\n"
#     "ROT180_CLOSER:\n"
#     "- CLOSER and FARTHER swap after 180° relocation.\n"
#     "\n"
#     "L90_LEFT_OF:\n"
#     "- After L90 relocation: an object that was CLOSER in the front view becomes on the RIGHT; "
#     "an object that was FARTHER becomes on the LEFT.\n"
#     "\n"
#     "L90_CLOSER:\n"
#     "- After L90 relocation: an object that was on the LEFT in the front view becomes CLOSER; "
#     "an object that was on the RIGHT becomes FARTHER.\n"
#     "\n"
#     "R90_LEFT_OF:\n"
#     "- After R90 relocation: an object that was CLOSER in the front view becomes on the LEFT; "
#     "an object that was FARTHER becomes on the RIGHT.\n"
#     "\n"
#     "R90_CLOSER:\n"
#     "- After R90 relocation: an object that was on the LEFT in the front view becomes FARTHER; "
#     "an object that was on the RIGHT becomes CLOSER.\n"
#     "\n"
#     "Apply the selected rule to update ONLY the relation required by QueryType.\n"
#     "Do NOT invent new rules. Do NOT skip rule application.\n"
#     "\n"
#     "Step 3 (Select A or B):\n"
#     "Using the updated relation, determine which candidate (A or B) satisfies the question.\n"
#     "Provide step-by-step reasoning only. Do NOT output a final answer letter.\n"
# )

#rule4
# REASONING_PROMPT = (
#     "Do NOT answer with just a letter. Think step by step.\n"
#     "\n"
#     "Step 1 (Extract front-view relation from the QUESTION text using X and Y):\n"
#     "From the front-view clause in the question:\n"
#     "- X = the first object mentioned.\n"
#     "- Y = the second object mentioned.\n"
#     "Extract ONLY the explicitly stated relation:\n"
#     "- If it says 'X is on the left and Y is on the right', set FrontRelation = LEFT_RIGHT.\n"
#     "- If it says 'X is closer and Y is farther', set FrontRelation = CLOSER_FARTHER.\n"
#     "Do NOT infer relations from the image.\n"
#     "\n"
#     "Step 2 (Select transformation + choose exactly one RuleKey):\n"
#     "You MUST first write:\n"
#     "Relocation = {L90 | R90 | ROT180}\n"
#     "QueryType = {ASK_LEFT | ASK_CLOSER}\n"
#     "FrontRelation = {LEFT_RIGHT | CLOSER_FARTHER}\n"
#     "\n"
#     "Determine Relocation from the question:\n"
#     "- 'moves 90° to the left' → L90\n"
#     "- 'moves 90° to the right' → R90\n"
#     "- 'moves 180°' → ROT180\n"
#     "This is viewer relocation around a fixed scene (NOT rotating the image).\n"
#     "\n"
#     "Determine QueryType from the question:\n"
#     "- asks which object appears on the LEFT → ASK_LEFT\n"
#     "- asks which object is CLOSER → ASK_CLOSER\n"
#     "\n"
#     "Now select EXACTLY ONE RuleKey below that matches (Relocation, QueryType, FrontRelation).\n"
#     "Each RuleKey determines whether the correct object is X or Y.\n"
#     "You MUST output: RuleKey = <one of the keys>.\n"
#     "\n"
#     "RuleKeys:\n"
#     "\n"
#     "ROT180_ASK_LEFT_FROM_LEFT_RIGHT → AnswerObject = Y\n"
#     "ROT180_ASK_CLOSER_FROM_CLOSER_FARTHER → AnswerObject = Y\n"
#     "\n"
#     "L90_ASK_LEFT_FROM_CLOSER_FARTHER → AnswerObject = Y\n"
#     "L90_ASK_CLOSER_FROM_LEFT_RIGHT → AnswerObject = X\n"
#     "\n"
#     "R90_ASK_LEFT_FROM_CLOSER_FARTHER → AnswerObject = X\n"
#     "R90_ASK_CLOSER_FROM_LEFT_RIGHT → AnswerObject = Y\n"
#     "\n"
#     "Important:\n"
#     "- Use ONLY the RuleKeys above.\n"
#     "- Do NOT derive a new rule.\n"
#     "- Do NOT skip selecting a RuleKey.\n"
#     "\n"
#     "Step 3 (Map X/Y to actual object name, then to A/B):\n"
#     "1) Determine which actual object name corresponds to AnswerObject (X or Y).\n"
#     "2) Look at the answer choices (A and B).\n"
#     "3) Identify which option (A or B) matches that object name.\n"
#     "4) Select that option as the final answer.\n"
#     "Do NOT assume X=A or Y=B.\n"
#     "Explicitly match the object name to the answer choices before selecting A or B.\n"
#     "\n"
#     "Provide step-by-step reasoning only. Do NOT output a final answer letter.\n"
# )


ANSWER_DERIVATION_PROMPT = (
    "You were asked the following question:\n\n"
    "{question_text}\n\n"
    "Your step-by-step analysis was:\n"
    "{reasoning_text}\n\n"
    "Based ONLY on your analysis above, what is the correct answer?\n"
    "Respond with ONLY a single capital letter (e.g., A or B). Do not explain."
)

# REASONING_PROMPT = (
#     "\nThink step by step about this spatial reasoning question:\n"
#     "1. Identify the objects mentioned and their spatial positions in the given viewpoint.\n"
#     "2. Consider how the viewpoint change affects the spatial relationships between objects.\n"
#     "3. Determine the answer based on the transformed spatial relationships.\n\n"
#     "Provide ONLY your step-by-step reasoning between <think> and </think> tags.\n"
#     "Do NOT give a final answer letter yet.\n\n"
#     "<think>\n"
# )

# ANSWER_DERIVATION_PROMPT = (
#     "You were asked the following spatial reasoning question:\n\n"
#     "{question_text}\n\n"
#     "Your step-by-step analysis of this question was:\n"
#     "<think>\n{reasoning_text}\n</think>\n\n"
#     "Based ONLY on your analysis above, what is the correct answer?\n"
#     "Respond with ONLY a single capital letter corresponding to the correct choice. Do not explain."
# )


class VLBenchmarkEvaluator:
    def __init__(self, model_path: str, base_image_path: str, tp: int = 4, backend: str = 'turbomind', no_image: bool = False, reasoning: bool = False):
        """
        Initialize the benchmark evaluator.

        Args:
            model_path: Path to the model (e.g., 'Qwen/Qwen2.5-VL-7B-Instruct')
            base_image_path: Base path for images)
            tp: Tensor parallelism for model inference
            backend: Backend to use ('turbomind' or 'pytorch')
            no_image: If True, run in text-only mode (remove images from prompts)
            reasoning: If True, use two-pass reasoning mode
        """
        self.model_path = model_path
        self.base_image_path = base_image_path
        self.model_name = model_path.split('/')[-1]  # Extract model name from path
        self.backend = backend
        self.no_image = no_image
        self.reasoning = reasoning


        self.gen_config = GenerationConfig(
            top_p=1.0,          #
            temperature=0.0,    # Deterministic sampling
            max_new_tokens=128, #
        )

        if self.reasoning:
            self.gen_config_reasoning = GenerationConfig(
                top_p=1.0,
                temperature=0.0,
                max_new_tokens=1024,
            )
            self.gen_config_answer = GenerationConfig(
                top_p=1.0,
                temperature=0.0,
                max_new_tokens=32,
            )

        # Initialize the pipeline with appropriate backend
        try:
            if backend == 'turbomind':
                engine_config = TurbomindEngineConfig(tp=tp)
                self.pipe = pipeline(model_path, backend_config=engine_config)
            else:  # pytorch backend
                # For PyTorch backend, let lmdeploy auto-detect the backend
                # but we can still pass tp through a PytorchEngineConfig if needed
                if tp > 1:
                    try:
                        from lmdeploy import PytorchEngineConfig

                        engine_config = PytorchEngineConfig(tp=tp)
                        self.pipe = pipeline(model_path, backend_config=engine_config)
                        print(f"✅ Initialized with PytorchEngineConfig (tp={tp})")
                    except Exception as config_error:
                        print(f"PytorchEngineConfig failed: {config_error}")
                        print(f"Trying TurbomindEngineConfig with tp={tp} as fallback...")
                        engine_config = TurbomindEngineConfig(tp=tp)
                        self.pipe = pipeline(model_path, backend_config=engine_config)
                        print(f"✅ Fallback to TurbomindEngineConfig successful (tp={tp})")
                else:
                    self.pipe = pipeline(model_path)
        except Exception as e:
            print(f"Failed to initialize with {backend} backend: {e}")
            print("Falling back to automatic backend detection...")
            # Final fallback: try turbomind first for multi-GPU models
            if tp > 1:
                try:
                    print(f"Trying TurbomindEngineConfig as final fallback (tp={tp})...")
                    engine_config = TurbomindEngineConfig(tp=tp)
                    self.pipe = pipeline(model_path, backend_config=engine_config)
                    print(f"✅ Final fallback to TurbomindEngineConfig successful (tp={tp})")
                except Exception as final_error:
                    print(f"TurbomindEngineConfig also failed: {final_error}")
                    print("❌ All configurations with tp failed!")
                    raise final_error
            else:
                self.pipe = pipeline(model_path)
        
        print(f"Initialized evaluator with model: {self.model_name} (target backend: {backend}, tp: {tp}, reasoning: {reasoning})")
    
    def load_test_data(self, test_file_path: str) -> List[Dict[str, Any]]:
        """
        Load test data from jsonl file.
        
        Args:
            test_file_path: Path to the test.jsonl file
            
        Returns:
            List of test entries
        """
        test_data = []
        with open(test_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                test_data.append(json.loads(line.strip()))
        
        print(f"Loaded {len(test_data)} test cases from {test_file_path}")
        return test_data
    
    def prepare_prompt_and_images(self, test_entry: Dict[str, Any]) -> tuple:
        """
        Prepare the prompt and images for model inference.
        
        Args:
            test_entry: Single test case from the jsonl file
            
        Returns:
            Tuple of (prompt_with_tokens, images_list)
        """
        problem = test_entry['problem']
        image_paths = test_entry['images']

        # Text-only mode: strip <image> tokens and return no images
        if self.no_image:
            prompt_with_tokens = problem.replace('<image>', '').strip()
            # Clean up any double newlines left after removing <image>
            while '\n\n\n' in prompt_with_tokens:
                prompt_with_tokens = prompt_with_tokens.replace('\n\n\n', '\n\n')
            return prompt_with_tokens, []

        # Count how many <image> tokens are in the problem
        image_token_count = problem.count('<image>')

        # Load images from paths
        images = []
        for img_path in image_paths:
            full_path = os.path.join(self.base_image_path, img_path)
            if os.path.exists(full_path):
                images.append(load_image(full_path))
            else:
                print(f"Warning: Image not found at {full_path}")
                continue

        # Check if image token count matches actual image count
        if image_token_count != len(images):
            print(f"Warning: Image token count ({image_token_count}) doesn't match loaded images count ({len(images)})")
            print(f"  Problem: {problem[:100]}...")
            print(f"  Image paths: {image_paths}")

        if "Qwen" in self.model_name or "InternVL" in self.model_name or "Molmo" in self.model_name:
        # if "Qwen" in self.model_name or "InternVL" in self.model_name or "Molmo" in self.model_name:
            # print("Replace <image> tokens with IMAGE_TOKEN for lmdeploy")
            prompt_with_tokens = problem.replace('<image>', IMAGE_TOKEN)
        else:
            prompt_with_tokens = problem.replace('<image>', "")
        # prompt_with_tokens = prompt_with_tokens + "\nALWAYS output in this FORMAT: <reasoning>Your analysis</reasoning>\n <answer>Captial letter</answer>\n "

        return prompt_with_tokens, images
    
    def extract_answer(self, response: str) -> str:
        """
        Extract the answer (A, B, or C) from the model response.
        
        Args:
            response: Raw model response
            
        Returns:
            Extracted answer letter or 'UNKNOWN' if not found
        """
        # Look for single capital letters A, B, or C
        patterns = [
            r'<answer>\s*([ABCDYN])\s*</answer>',  # Match <answer>B</answer>
            r'\b([ABCDYN])\b',  # Single letter surrounded by word boundaries
            # r'answer[:\s]+([ABC])',  # "answer: A" or "answer A"
            # r'([ABC])(?:\.|$)',  # A followed by period or end of string
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, response, re.IGNORECASE)
            if matches:
                return matches[0].upper()
        
        # If no clear pattern found, return the response for manual inspection
        return 'UNKNOWN'
    
    def _extract_response_text(self, response) -> str:
        """Extract text from various lmdeploy response formats."""
        if hasattr(response, 'text'):
            return response.text
        elif isinstance(response, str):
            return response
        elif isinstance(response, list) and len(response) > 0:
            return str(response[0])
        else:
            return str(response)

    def _extract_answer_from_pass2(self, response: str) -> str:
        """
        Extract the answer letter from pass 2 (answer derivation) response.
        Pass 2 output should be very short — ideally just a single capital letter.
        """
        response = response.strip()

        # 1. If response wraps in <answer> tags
        tag_match = re.search(r'<answer>\s*([ABCDYN])\s*</answer>', response, re.IGNORECASE)
        if tag_match:
            return tag_match.group(1).upper()

        # 2. If the entire response is a single letter
        if len(response) == 1 and response.upper() in 'ABCDYN':
            return response.upper()

        # 3. First character if it's a valid answer letter
        if response and response[0].upper() in 'ABCDYN':
            return response[0].upper()

        # 4. Last single capital letter (final conclusion, not first mention)
        letter_matches = re.findall(r'\b([ABCDYN])\b', response)
        if letter_matches:
            return letter_matches[-1].upper()

        return 'UNKNOWN'

    def evaluate_single(self, test_entry: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate a single test case.

        Args:
            test_entry: Single test case

        Returns:
            Result dictionary with original entry, model response, and evaluation metrics
        """
        try:
            # Prepare prompt and images
            prompt, images = self.prepare_prompt_and_images(test_entry)

            if self.reasoning:
                # ===== TWO-PASS REASONING MODE =====

                # --- Pass 1: Generate reasoning ---
                # Strip "Only answer with..." instruction that conflicts with reasoning
                reasoning_prompt = re.sub(
                    r'Only answer with[^\n]*\.?\n?', '', prompt
                ).strip()
                reasoning_prompt += REASONING_PROMPT

                # reasoning_prompt = prompt + REASONING_PROMPT


                if self.no_image:
                    response_pass1 = self.pipe(reasoning_prompt, gen_config=self.gen_config_reasoning)
                else:
                    response_pass1 = self.pipe((reasoning_prompt, images), gen_config=self.gen_config_reasoning)

                reasoning_raw = self._extract_response_text(response_pass1)

                # Extract reasoning content (model output starts inside <think> since prompt ends with it)
                # think_match = re.search(r'(.*?)(?:</think>|$)', reasoning_raw, re.DOTALL)
                # if think_match:
                #     reasoning_text = think_match.group(1).strip()
                # else:
                #     reasoning_text = reasoning_raw.strip()



                # Extract reasoning: strip any trailing answer letter the model may have added
                reasoning_text = reasoning_raw.strip()
                # Remove trailing single letter answer if model ignored "no answer" instruction
                reasoning_text = re.sub(r'\n+[A-Z]\.?\s*$', '', reasoning_text).strip()

                # --- Pass 2: Derive answer from reasoning (text-only) ---
                question_text = test_entry['problem'].replace('<image>', '').strip()
                while '\n\n\n' in question_text:
                    question_text = question_text.replace('\n\n\n', '\n\n')

                answer_prompt = ANSWER_DERIVATION_PROMPT.format(
                    question_text=question_text,
                    reasoning_text=reasoning_text
                )

                response_pass2 = self.pipe(answer_prompt, gen_config=self.gen_config_answer)
                answer_raw = self._extract_response_text(response_pass2)

                model_answer = self._extract_answer_from_pass2(answer_raw)

                ground_truth = test_entry['answer']
                is_correct = model_answer == ground_truth

                result = {
                    'original_entry': test_entry,
                    'model_name': self.model_name,
                    'model_reasoning': reasoning_text,
                    'model_reasoning_raw': reasoning_raw,
                    'model_answer_response': answer_raw.strip(),
                    'model_response': answer_raw.strip(),
                    'extracted_answer': model_answer,
                    'ground_truth': ground_truth,
                    'is_correct': is_correct,
                    'task_type': test_entry.get('metadata', {}).get('task_type', 'unknown'),
                    'reasoning_mode': True,
                    'timestamp': datetime.now().isoformat()
                }
                return result

            else:
                # ===== STANDARD MODE (no reasoning) =====

                # Text-only mode: pass prompt without images
                if self.no_image:
                    response = self.pipe(prompt, gen_config=self.gen_config)
                else:
                    response = self.pipe((prompt, images), gen_config=self.gen_config)

                response_text = self._extract_response_text(response)

                # Extract model's answer
                model_answer = self.extract_answer(response_text)

                # Check if correct
                ground_truth = test_entry['answer']
                is_correct = model_answer == ground_truth

                # Prepare result
                result = {
                    'original_entry': test_entry,
                    'model_name': self.model_name,
                    'model_response': response.text if hasattr(response, 'text') else str(response),
                    'extracted_answer': model_answer,
                    'ground_truth': ground_truth,
                    'is_correct': is_correct,
                    'task_type': test_entry.get('metadata', {}).get('task_type', 'unknown'),
                    'timestamp': datetime.now().isoformat()
                }
                return result

        except Exception as e:
            print(f"Error processing test case: {e}")
            error_result = {
                'original_entry': test_entry,
                'model_name': self.model_name,
                'model_response': f"ERROR: {str(e)}",
                'extracted_answer': 'ERROR',
                'ground_truth': test_entry['answer'],
                'is_correct': False,
                'task_type': test_entry.get('metadata', {}).get('task_type', 'unknown'),
                'timestamp': datetime.now().isoformat()
            }
            if self.reasoning:
                error_result['model_reasoning'] = f"ERROR: {str(e)}"
                error_result['model_reasoning_raw'] = ''
                error_result['model_answer_response'] = ''
                error_result['reasoning_mode'] = True
            return error_result

    def _parse_task_name(self, task_name):
        """Parse task name to extract dataset, task type, and prompt style"""
        parts = task_name.lower().split('_')

        dataset = 'unknown'
        remaining = task_name

        if task_name.startswith('face_'):
            dataset = 'face'
            remaining = task_name[5:]
        elif task_name.startswith('car_'):
            dataset = 'car'
            remaining = task_name[4:]
        elif task_name.startswith('object_'):
            dataset = 'object'
            remaining = task_name[7:]
        elif task_name.startswith('infinigen_'):
            dataset = 'infinigen'
            remaining = task_name[10:]

        # Extract task type
        if 'identity' in remaining:
            task_type = 'identity'
        elif 'rotation_classification' in remaining:
            task_type = 'rotation_classification'
        elif 'rotation_imagination' in remaining:
            task_type = 'rotation_imagination'
        elif 'mental_rotation' in remaining:
            task_type = 'mental_rotation'
        elif 'rotation_selection' in remaining:
            task_type = 'rotation_selection'
        elif 'spatial_relation_grounding' in remaining:
            task_type = 'spatial_relation_grounding'
        elif 'spatial_relation_transformation' in remaining:
            task_type = 'spatial_relation_transformation'
        elif 'spatial_relationship_dynamic' in remaining:
            task_type = 'spatial_relationship_dynamic'
        elif 'spatial_relationship' in remaining:
            task_type = 'spatial_relationship'
        elif 'canonical' in remaining or 'view_selection' in remaining:
            task_type = 'view_selection'
        else:
            task_type = 'unknown'

        # Extract prompt style
        prompt_style = 'default'
        details = []
        known_styles = ['imagefirst', 'textfirst', 'interleaved', 'own_perspective', 'viewer_perspective']
        for style in known_styles:
            if style in remaining:
                prompt_style = style

        # Additional details
        for d in ['left', 'right', 'back', 'front', 'partial_occlusion', 'full_occlusion', 'no_occlusion', 'w_premise', 'wo_premise']:
            if d in remaining:
                details.append(d)

        return {
            'dataset': dataset,
            'task_type': task_type,
            'prompt_style': prompt_style,
            'details': details,
            'full_name': task_name
        }

    def _organize_results(self, task_type_stats):
        """Organize results by dataset and task type with prompt style aggregation"""
        organized = {}
        
        for task_name, stats in task_type_stats.items():
            parsed = self._parse_task_name(task_name)
            dataset = parsed['dataset']
            task_type = parsed['task_type']
            prompt_style = parsed['prompt_style']
            
            # Initialize nested structure
            if dataset not in organized:
                organized[dataset] = {}
            if task_type not in organized[dataset]:
                organized[dataset][task_type] = {
                    'by_prompt_style': {},
                    'all_samples': []
                }
            
            # Store by prompt style
            if prompt_style not in organized[dataset][task_type]['by_prompt_style']:
                organized[dataset][task_type]['by_prompt_style'][prompt_style] = []
            
            organized[dataset][task_type]['by_prompt_style'][prompt_style].append({
                'task_name': task_name,
                'stats': stats,
                'details': parsed['details']
            })
            
            # Store all samples for overall calculation
            organized[dataset][task_type]['all_samples'].append(stats)
        
        return organized

    def _calculate_aggregated_stats(self, samples_list):
        """Calculate aggregated statistics from a list of sample stats"""
        total_correct = sum(s['correct'] for s in samples_list)
        total_samples = sum(s['total'] for s in samples_list)
        accuracy = total_correct / total_samples if total_samples > 0 else 0
        
        return {
            'accuracy': accuracy,
            'correct': total_correct,
            'total': total_samples,
            'count': len(samples_list)
        }

    def _print_custom_aggregations(self, task_type_stats):
        """Print custom aggregated results for rotation selection and spatial relation transformation"""

        # 1. Rotation Selection: aggregate by direction (back/left/right) + overall
        rotation_directions = {'back': [], 'left': [], 'right': []}
        rotation_all = []

        for task_name, stats in task_type_stats.items():
            if 'rotation_selection' in task_name:
                rotation_all.append(stats)
                for direction in rotation_directions:
                    if f'_{direction}_' in task_name:
                        rotation_directions[direction].append(stats)
                        break

        if rotation_all:
            print(f"\n📊 ROTATION SELECTION - BY DIRECTION:")
            print(f"{'-'*50}")
            for direction in ['back', 'left', 'right']:
                if rotation_directions[direction]:
                    agg = self._calculate_aggregated_stats(rotation_directions[direction])
                    print(f"  {direction:>10}: {agg['accuracy']:.3f} ({agg['correct']}/{agg['total']})")
            overall = self._calculate_aggregated_stats(rotation_all)
            print(f"  {'OVERALL':>10}: {overall['accuracy']:.3f} ({overall['correct']}/{overall['total']})")

        # 2. Spatial Relation Transformation: aggregate by premise type (w_premise / wo_premise)
        premise_groups = {'w_premise': [], 'wo_premise': []}
        transformation_all = []

        for task_name, stats in task_type_stats.items():
            if 'spatial_relation_transformation' in task_name:
                transformation_all.append(stats)
                if 'wo_premise' in task_name:
                    premise_groups['wo_premise'].append(stats)
                elif 'w_premise' in task_name:
                    premise_groups['w_premise'].append(stats)

        if transformation_all:
            print(f"\n📊 SPATIAL RELATION TRANSFORMATION - BY PREMISE:")
            print(f"{'-'*50}")
            for premise_type in ['w_premise', 'wo_premise']:
                if premise_groups[premise_type]:
                    agg = self._calculate_aggregated_stats(premise_groups[premise_type])
                    print(f"  {premise_type:>12}: {agg['accuracy']:.3f} ({agg['correct']}/{agg['total']})")
            overall = self._calculate_aggregated_stats(transformation_all)
            print(f"  {'OVERALL':>12}: {overall['accuracy']:.3f} ({overall['correct']}/{overall['total']})")

    def _print_enhanced_results(self, summary, task_type_stats, model_name, output_file_path, correct_count, total_results):
        """Print enhanced evaluation results with categorization and grouping"""
        
        print(f"\n{'='*80}")
        print(f"🎉 EVALUATION COMPLETE!")
        print(f"{'='*80}")
        print(f"Model: {model_name}")
        print(f"Overall Accuracy: {summary['overall_accuracy']:.3f} ({correct_count}/{total_results})")
        print(f"Total Test Cases: {total_results}")

        # Print per-task_type accuracy (raw metadata task_type)
        print(f"\n📊 PER TASK_TYPE ACCURACY:")
        print(f"{'='*80}")
        print(f"  {'task_type':<60} {'Acc':>7} {'Correct':>8} {'Total':>6}")
        print(f"  {'-'*60} {'-'*7} {'-'*8} {'-'*6}")
        for task_type_name in sorted(task_type_stats.keys()):
            stats = task_type_stats[task_type_name]
            print(f"  {task_type_name:<60} {stats['accuracy']:>7.3f} {stats['correct']:>8}/{stats['total']:<6}")
        print(f"  {'-'*60} {'-'*7} {'-'*8} {'-'*6}")
        print(f"  {'OVERALL':<60} {summary['overall_accuracy']:>7.3f} {correct_count:>8}/{total_results:<6}")

        # Print custom aggregations (rotation selection by direction, transformation by premise)
        self._print_custom_aggregations(task_type_stats)

        # Organize results
        organized = self._organize_results(task_type_stats)
        
        # Print results by dataset and task type
        print(f"\n📊 DETAILED RESULTS BY DATASET AND TASK TYPE:")
        print(f"{'='*80}")
        
        dataset_order = ['object', 'car', 'face', 'infinigen']  # Preferred order
        task_order = ['identity', 'rotation_classification', 'rotation_imagination', 'mental_rotation',
                       'rotation_selection', 'view_selection', 'spatial_relation_grounding',
                       'spatial_relation_transformation', 'spatial_relationship_dynamic', 'spatial_relationship']
        
        dataset_summaries = {}
        
        for dataset in dataset_order:
            if dataset not in organized:
                continue
                
            print(f"\n🎯 {dataset.upper()} DATASET:")
            print(f"{'-'*50}")
            
            dataset_all_samples = []
            
            for task_type in task_order:
                if task_type not in organized[dataset]:
                    continue
                    
                task_data = organized[dataset][task_type]
                
                # Calculate overall task accuracy
                overall_stats = self._calculate_aggregated_stats(task_data['all_samples'])
                dataset_all_samples.extend(task_data['all_samples'])
                
                print(f"\n  📋 {task_type.replace('_', ' ').title()}:")
                print(f"    Overall: {overall_stats['accuracy']:.3f} ({overall_stats['correct']}/{overall_stats['total']}) - {overall_stats['count']} variants")
                
                # Print by prompt style if there are multiple styles
                if len(task_data['by_prompt_style']) > 1:
                    print(f"    By prompt style:")
                    for prompt_style, samples in task_data['by_prompt_style'].items():
                        style_stats = self._calculate_aggregated_stats([s['stats'] for s in samples])
                        print(f"      • {prompt_style}: {style_stats['accuracy']:.3f} ({style_stats['correct']}/{style_stats['total']}) - {style_stats['count']} variants")
                        
                        # Show individual variants if there are multiple
                        if len(samples) > 1:
                            for sample in samples:
                                details_str = ", ".join(sample['details']) if sample['details'] else ""
                                if details_str:
                                    details_str = f" ({details_str})"
                                print(f"        - {sample['task_name']}: {sample['stats']['accuracy']:.3f}{details_str}")
                else:
                    # Single prompt style, show individual tasks if multiple
                    prompt_style = list(task_data['by_prompt_style'].keys())[0]
                    samples = task_data['by_prompt_style'][prompt_style]
                    if len(samples) > 1:
                        print(f"    Breakdown:")
                        for sample in samples:
                            details_str = ", ".join(sample['details']) if sample['details'] else ""
                            if details_str:
                                details_str = f" ({details_str})"
                            print(f"      • {sample['task_name']}: {sample['stats']['accuracy']:.3f} ({sample['stats']['correct']}/{sample['stats']['total']}){details_str}")
            
            # Dataset summary
            dataset_summary = self._calculate_aggregated_stats(dataset_all_samples)
            dataset_summaries[dataset] = dataset_summary
            print(f"\n  🎯 {dataset.upper()} DATASET SUMMARY: {dataset_summary['accuracy']:.3f} ({dataset_summary['correct']}/{dataset_summary['total']})")
        
        # Overall summary by dataset
        print(f"\n📈 DATASET COMPARISON:")
        print(f"{'-'*50}")
        for dataset in dataset_order:
            if dataset in dataset_summaries:
                stats = dataset_summaries[dataset]
                print(f"  {dataset.upper():>8}: {stats['accuracy']:.3f} ({stats['correct']:>3}/{stats['total']:>3})")
        
        # Task type comparison across datasets
        print(f"\n📈 TASK TYPE COMPARISON:")
        print(f"{'-'*50}")
        
        task_type_summaries = {}
        for task_type in task_order:
            all_task_samples = []
            for dataset in organized.values():
                if task_type in dataset:
                    all_task_samples.extend(dataset[task_type]['all_samples'])
            
            if all_task_samples:
                task_summary = self._calculate_aggregated_stats(all_task_samples)
                task_type_summaries[task_type] = task_summary
                print(f"  {task_type.replace('_', ' ').title():>15}: {task_summary['accuracy']:.3f} ({task_summary['correct']:>3}/{task_summary['total']:>3})")
        
        # Prompt style analysis
        print(f"\n📈 PROMPT STYLE ANALYSIS:")
        print(f"{'-'*50}")
        
        prompt_style_summaries = {}
        for dataset_data in organized.values():
            for task_data in dataset_data.values():
                for prompt_style, samples in task_data['by_prompt_style'].items():
                    if prompt_style not in prompt_style_summaries:
                        prompt_style_summaries[prompt_style] = []
                    prompt_style_summaries[prompt_style].extend([s['stats'] for s in samples])
        
        for prompt_style, samples in prompt_style_summaries.items():
            if len(samples) > 1:  # Only show if there are multiple samples
                style_summary = self._calculate_aggregated_stats(samples)
                print(f"  {prompt_style:>15}: {style_summary['accuracy']:.3f} ({style_summary['correct']:>3}/{style_summary['total']:>3}) - {style_summary['count']} tasks")
        
        print(f"\n📁 Results saved to: {output_file_path}")
        
        return organized, dataset_summaries, task_type_summaries, prompt_style_summaries


    def evaluate_all(self, test_file_path: str, output_file_path: str = None) -> Dict[str, Any]:
        """
        Evaluate all test cases and save results.
        
        Args:
            test_file_path: Path to test.jsonl file
            output_file_path: Path to save results (optional)
            
        Returns:
            Summary statistics and all results
        """
        # Load test data
        test_data = self.load_test_data(test_file_path)
        
        # Process all test cases
        results = []
        correct_count = 0
        task_type_stats = {}
        
        print("Processing test cases...")
        try:
            for test_entry in tqdm(test_data):
                result = self.evaluate_single(test_entry)
                results.append(result)
                
                # Update statistics
                if result['is_correct']:
                    correct_count += 1
                
                task_type = result['task_type']
                if task_type not in task_type_stats:
                    task_type_stats[task_type] = {'total': 0, 'correct': 0}
                task_type_stats[task_type]['total'] += 1
                if result['is_correct']:
                    task_type_stats[task_type]['correct'] += 1
            
            print("✓ All test cases processed successfully!")
            
        except Exception as e:
            print(f"Warning: Exception during processing: {e}")
            print("Continuing with partial results...")
        
        # Calculate accuracy by task type
        for task_type in task_type_stats:
            stats = task_type_stats[task_type]
            stats['accuracy'] = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
        
        # Prepare summary
        summary = {
            'model_name': self.model_name,
            'total_cases': len(results),  # Use actual results count
            'correct_cases': correct_count,
            'overall_accuracy': correct_count / len(results) if len(results) > 0 else 0,
            'task_type_breakdown': task_type_stats,
            'evaluation_timestamp': datetime.now().isoformat()
        }
        
        # Save results
        if output_file_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file_path = f"evaluation_results_{self.model_name}_{timestamp}.jsonl"
        
        try:
            with open(output_file_path, 'w', encoding='utf-8') as f:
                # Write summary as first line
                f.write(json.dumps(summary) + '\n')
                # Write all results
                for result in results:
                    f.write(json.dumps(result) + '\n')
            print(f"✓ Results saved to: {output_file_path}")
        except Exception as e:
            print(f"Error saving results: {e}")
        
        organized_results, dataset_summaries, task_summaries, prompt_summaries = self._print_enhanced_results(
                    summary, task_type_stats, self.model_name, output_file_path, correct_count, len(results)
                )
        
        print(f"\n📁 Results saved to: {output_file_path}")
        
        # Try to cleanup pipeline gracefully to avoid the async error
        try:
            if hasattr(self.pipe, 'close'):
                self.pipe.close()
            elif hasattr(self.pipe, 'engine') and hasattr(self.pipe.engine, 'close'):
                self.pipe.engine.close()
        except Exception as cleanup_error:
            print(f"Note: Pipeline cleanup warning (this is usually harmless): {cleanup_error}")
        
        return {
            'summary': summary,
            'results': results
        }
