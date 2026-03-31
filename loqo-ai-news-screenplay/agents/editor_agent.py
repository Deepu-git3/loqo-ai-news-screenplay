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

def editor_agent(state: dict) -> dict:
    """
    Agent 2 — News Editor Agent
    - Reads extracted article content
    - Writes 60-120 second anchor narration
    - Breaks into time-based segments
    """
    print("\n✍️  Agent 2: Writing anchor narration...")

    article = state["article"]
    retry_count = state.get("retry_count", 0)

    prompt = f"""
You are a professional TV news anchor script writer.

Article Title: {article['title']}
Key Facts: {article.get('key_facts', 'Extract facts from the article body directly')}
Article Body: {article['body'][:3000]}

Write a professional TV news anchor narration script for a 60-120 second broadcast.

STRICT RULES:
1. Sound like a real TV news anchor (NDTV, CNN style)
2. Start with a strong hook like "Breaking tonight..." or "Good evening..."
3. Cover: opening → key facts → details → response/update → closing
4. Each segment should be 10-20 seconds of speaking time
5. Total must be between 60-120 seconds
6. No robotic language, no "As per the report", no "According to the article"
7. Keep narration concise, professional, and engaging
8. Create exactly 5-6 segments

Return ONLY a valid JSON object in this exact format, nothing else:
{{
  "total_duration_sec": 90,
  "segments": [
    {{
      "segment_id": 1,
      "start_time": "00:00",
      "end_time": "00:12",
      "anchor_narration": "Good evening. Breaking news tonight..."
    }},
    {{
      "segment_id": 2,
      "start_time": "00:12",
      "end_time": "00:25",
      "anchor_narration": "Officials say that..."
    }}
  ]
}}
"""

    response = llm.invoke(prompt)
    raw = response.content.strip()

    # Clean response if it has markdown code blocks
    if "```json" in raw:
        raw = raw.split("```json")[1].split("```")[0].strip()
    elif "```" in raw:
        raw = raw.split("```")[1].split("```")[0].strip()

    try:
        script = json.loads(raw)
        print(f"✅ Narration written — {script['total_duration_sec']} seconds")
        print(f"✅ Total segments: {len(script['segments'])}")
        return {**state, "segments": script["segments"],
                "total_duration_sec": script["total_duration_sec"]}

    except json.JSONDecodeError as e:
        print(f"❌ JSON parsing failed: {e}")
        print(f"Raw response: {raw[:500]}")
        return {**state, "segments": [], "error": f"Editor JSON parse error: {e}"}