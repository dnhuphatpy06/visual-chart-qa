"""Prompt đánh giá (Appendix N.3) và phân loại độ phức tạp (Appendix N.4) của paper, giữ nguyên văn.

- N.3.1 `STANDARDIZATION_PROMPT`: LLM chuẩn hóa đáp án đúng và dự đoán thành JSON
  {"ground_truth_filtered", "response_filtered"}, sau đó so khớp số học (sai số 5%) hoặc chuỗi.
- N.3.2 `LLM_JUDGE_PROMPT`: LLM-as-a-Judge trả "True"/"False" (GPT-Accuracy).
- N.4.1 `VISUAL_COMPLEXITY_PROMPT` (chỉ có ảnh) và N.4.2 `REASONING_COMPLEXITY_PROMPT` (ảnh + câu hỏi):
  nhãn Easy/Medium/Hard dạng JSON — dùng cho phân tích kết quả theo độ khó (notebook 08).

Usage:
    from src.prompts.evaluation_prompt import STANDARDIZATION_PROMPT
    text = STANDARDIZATION_PROMPT.format(query="...", ground_truth="20K", response="21000")
"""

STANDARDIZATION_PROMPT = """Instruction:
You are given a question, a ground truth answer, and a model's predicted answer. Your task is to determine whether the prediction is correct.
Follow these steps exactly:
1. If both answers are numeric, first extract the numeric portion of each value.
• Normalize both answers carefully by checking both the <groundtruth answer> and <predicted answer> values in context.
• If both values include the same unit (e.g., K, M, B, or their full-word equivalents like thousand, million, billion), do not scale. Simply strip the unit and compare the base numbers.
• Example: 20K vs 21K → compare 20 vs 21.
• If one value has a unit and the other is already scaled (e.g., 21K vs 21000), convert the unit-based value to its full numeric form before comparison.
• Example: 21K vs 21000 → compare 21000 vs 21000.
• If only one value includes a unit and the other is not clearly scaled, strip the unit and compare only the numeric parts (without scaling either).
• Examples:
– 16M vs 16 → compare 16 vs 16
– 500M vs 500 → compare 500 vs 500
• Apply scaling only when the context requires it, based on whether the values represent scaled vs. unscaled forms of the same quantity.
• Additional examples:
– 20K vs 21K → compare 20 vs 21
– 20K vs 21000 → compare 20000 vs 21000
– 16M vs 16 → compare 16 vs 16
– 500 vs 500M → compare 500 vs 500
– 142.6 vs 1,350 million → compare 142.6 vs 1350
– 170.0 vs 160 million → compare 170 vs 160
– 20B vs 21 → compare 20 vs 21
• Convert number words (e.g., ten, eleven, forty-two) to digits.
• Remove commas, currency symbols, and surrounding text.
• Ignore case when processing text.
2. If the answers are not numeric, return the string response.
Return a JSON object in the following format:
{{
"ground_truth_filtered": <normalized ground truth value>,
"response_filtered": <normalized predicted value>
}}
Input Format:
<question> {query}
<groundtruth answer> {ground_truth}
<response> {response}
"""

LLM_JUDGE_PROMPT = """Instruction:
Given multiple QA pairs and the corresponding predictions, evaluate the correctness of each prediction. Return only a single word: "True" or "False".
If the ground truth answer is a numeric value (with or without units), allow a 5% error tolerance when comparing against the prediction.
Input Format:
<question> {query}
<groundtruth answer> {ground_truth}
<response> {response}
"""

VISUAL_COMPLEXITY_PROMPT = """Instruction:
You are a data analyst, skilled at visually interpreting charts. You are shown only a chart image, with no additional context or question. Your task is to assess the visual complexity of the chart based solely on what you see.
Think step by step:
• Count the number of visible elements (e.g., data points, lines, bars, rings, legends, labels, colors, gridlines).
• Assess how cluttered or clean the layout appears.
• Judge whether understanding the chart requires visual comparisons, dense reading, or reasoning over multiple components.
• Examine the clarity of legends, axis ticks, text placement, and grouping.
Charts tend to be visually complex if they include:
• Multiple nested or layered elements
• 3D perspectives or overlapping dimensions
• Low contrast or overlapping visual elements
• Radar/polar charts with filled or intersecting shapes
• Multi-axis designs (e.g., dual Y-axes)
• Overlaid plot types (e.g., bars + lines)
• Dense scatter plots with tightly packed points
• Stacked formats requiring segment comparison
• Ambiguous or visually similar elements that are hard to distinguish
When in doubt — especially in the presence of distortion, depth, layering, or ambiguity — prefer labeling as Hard.
Respond in the following JSON format:
{{
"label": "Easy / Medium / Hard",
"reasoning": "Step-by-step explanation of how you reached your conclusion."
}}
"""

REASONING_COMPLEXITY_PROMPT = """Instruction:
You are a data analyst, skilled at solving visual questions over chart images. You are shown a chart image and a corresponding question. Your task is to assess the reasoning complexity required to answer the question correctly.
Think step by step:
1. Identify the key visual elements referenced by the question.
2. Determine the number of distinct reasoning steps needed to answer it.
3. Evaluate the complexity of each step, considering:
• The need for precise perception (e.g., color or shape differentiation, relative positioning)
• Cross-referencing multiple regions, axes, or visual types
• Complex chart features (e.g., stacked vs. overlayed areas, 3D perspective)
• Occlusion or ambiguity in label visibility (e.g., overlapping text or hidden legends)
• Requirement for highly precise numerical interpretation (especially in visually challenging layouts)
Typically Hard cases include:
• Area charts requiring distinction between stacking vs overlay
• 3D charts with visual distortion or unclear projections
• Double-ring pie charts requiring ring disambiguation
• Radar charts with overlapping regions
• Multi-axis charts with axis disambiguation needs
• Perceptually ambiguous cases (e.g., boxplots with red boxes and red medians)
• Multi-step numerical comparison questions (e.g., "How much higher is X than Y?")
• Charts with occluded or obscured labels or legends
Typically Medium cases include:
• Multi-bar or multi-line charts with separated groups
• Node-link diagrams requiring structured inspection
• Two-step quantitative reasoning (e.g., compute and compare X and Y)
• Tasks involving comparison or arithmetic over multiple extracted values
Typically Easy cases include:
• Annotated charts where answers can be read off directly
• Questions solvable via clearly readable text
• Simple selection (e.g., identifying the maximum value)
Respond in the following JSON format:
{{
"label": "Easy / Medium / Hard",
"reasoning": "Step-by-step explanation of how you reached your conclusion."
}}
Input Format:
<question> {query}
"""
