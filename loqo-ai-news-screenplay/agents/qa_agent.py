import os
import json
from dotenv import load_dotenv
from langchain_google_vertexai import ChatVertexAI

load_dotenv()

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "vertex_ai_app_key.json")

llm = ChatVertexAI(
    model_name="gemini-2.5-pro",
    project=os.getenv("VERTEX_PROJECT_ID"),
    location=os.getenv("VERTEX_LOCATION", "us-central1"),
)

def qa_agent(state: dict) -> dict:
    """
    Agent 4 — QA / Reviewer Agent
    - Scores the generated broadcast screenplay
    - Checks 5 criteria scored 1-5
    - Triggers targeted retries for weak sections
    - Max 3 retry rounds
    """
    print("\n🔍 Agent 4: Reviewing screenplay quality...")

    article = state["article"]
    segments = state.get("final_segments", [])
    retry_count = state.get("retry_count", 0)

    prompt = f"""
You are a senior TV news broadcast editor and quality reviewer.

Review this broadcast screenplay and score it strictly.

Article Title: {article['title']}
Key Facts: {article['key_facts']}

Generated Segments:
{json.dumps(segments, indent=2)}

Score each criterion from 1 to 5:
1 = poor, 2 = weak, 3 = acceptable, 4 = good, 5 = excellent

CRITERIA:
1. Story Structure & Flow
   - Clear start, middle, ending?
   - Story progresses smoothly?
   - Ending closes properly?

2. Hook & Engagement
   - First 1-2 lines create interest?
   - Narration engaging for news audience?
   - Avoids sounding flat or copied?

3. Narration Quality
   - Sounds like real TV news?
   - Language concise and professional?
   - No repetition or robotic phrasing?

4. Visual Planning & Placement
   - Every segment has clear visual?
   - Source images used at right moments?
   - Visual switches match narration timing?

5. Headline & Subheadline Quality
   - Headlines change every segment?
   - Match current narration beat?
   - Short, clear, broadcast-friendly?

EXTRA CHECKS:
- Factual grounding: no invented claims
- Duration fit: 60-120 seconds total
- No repeated facts/headlines/visuals
- Timeline coherence

PASS RULES:
- No criterion below 3
- Overall average must be 4.0 or above

Return ONLY a valid JSON object, nothing else:
{{
  "scores": {{
    "story_structure": 4,
    "hook_engagement": 3,
    "narration_quality": 4,
    "visual_planning": 4,
    "headline_quality": 3
  }},
  "average": 3.6,
  "passed": false,
  "failed_criteria": ["hook_engagement", "headline_quality"],
  "retry_target": "editor",
  "feedback": {{
    "story_structure": "Good flow from opening to close",
    "hook_engagement": "Opening line is weak, needs stronger hook",
    "narration_quality": "Professional tone maintained throughout",
    "visual_planning": "Good use of source images",
    "headline_quality": "Headlines too similar across segments"
  }},
  "overall_feedback": "Retry the editor for better hook and narration"
}}

retry_target must be one of: "editor", "visual", "both", null
- "editor" if narration/hook/structure fails
- "visual" if visual/headline fails
- "both" if multiple areas fail
- null if all pass
"""

    response = llm.invoke(prompt)
    raw = response.content.strip()

    # Clean response if it has markdown code blocks
    if "```json" in raw:
        raw = raw.split("```json")[1].split("```")[0].strip()
    elif "```" in raw:
        raw = raw.split("```")[1].split("```")[0].strip()

    try:
        qa_result = json.loads(raw)

        print(f"\n📊 QA Scores:")
        for criterion, score in qa_result["scores"].items():
            print(f"   {criterion}: {score}/5")
        print(f"   Average: {qa_result['average']}")
        print(f"   Passed: {qa_result['passed']}")

        if not qa_result["passed"]:
            print(f"   Retry Target: {qa_result['retry_target']}")
            print(f"   Feedback: {qa_result['overall_feedback']}")

        return {
            **state,
            "qa_scores": qa_result["scores"],
            "qa_average": qa_result["average"],
            "qa_passed": qa_result["passed"],
            "qa_feedback": qa_result["feedback"],
            "retry_target": qa_result.get("retry_target", None),
            "overall_feedback": qa_result.get("overall_feedback", ""),
            "retry_count": retry_count
        }

    except json.JSONDecodeError as e:
        print(f"❌ QA JSON parsing failed: {e}")
        return {
            **state,
            "qa_scores": {},
            "qa_average": 0,
            "qa_passed": False,
            "retry_target": "both",
            "retry_count": retry_count
        }