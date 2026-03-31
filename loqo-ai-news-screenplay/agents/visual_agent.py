import os
import json
from dotenv import load_dotenv
from langchain_google_vertexai import ChatVertexAI

load_dotenv()

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "vertex_ai_app_key.json")

llm = ChatVertexAI(
    model_name="gemini-2.5-flash",
    project=os.getenv("VERTEX_PROJECT_ID"),
    location=os.getenv("VERTEX_LOCATION", "us-central1"),
)

def visual_agent(state: dict) -> dict:
    """
    Agent 3 — Visual Packaging Agent
    - Plans segment-wise visuals
    - Assigns source images or AI visual prompts
    - Generates headlines, subheadlines, tags
    - Plans transitions
    """
    print("\n🎨 Agent 3: Planning visuals and headlines...")

    article = state["article"]
    segments = state["segments"]
    images = article.get("images", [])
    top_image = article.get("top_image", None)

    # Prepare image list for prompt
    image_list = []
    if top_image:
        image_list.append(top_image)
    image_list.extend(images)
    image_list = list(dict.fromkeys(image_list))[:5]  # Remove duplicates, keep top 5

    prompt = f"""
You are a professional TV news visual director and headline writer.

Article Title: {article['title']}
Key Facts: {article['key_facts']}
Available Source Images: {json.dumps(image_list)}

Segments to plan visuals for:
{json.dumps(segments, indent=2)}

For EACH segment, create a complete visual package.

STRICT RULES:
1. Headlines must be SHORT (max 5 words), punchy, broadcast-friendly
2. Subheadlines must be SHORT (max 8 words)
3. Every segment MUST have either source_image_url OR ai_support_visual_prompt
4. Use source images for opening and closing segments
5. Use AI visual prompts for middle segments if no images available
6. Top tags must be one of: BREAKING, LIVE, DEVELOPING, UPDATE, LATEST
7. Layouts must be one of: anchor_left + source_visual_right, anchor_left + ai_support_visual_right
8. Transitions must be one of: cut, crossfade, slide, fade_out
9. Headlines must CHANGE for every segment
10. AI visual prompts must be realistic, news-style descriptions

Return ONLY a valid JSON object in this exact format, nothing else:
{{
  "visual_segments": [
    {{
      "segment_id": 1,
      "layout": "anchor_left + source_visual_right",
      "main_headline": "Fire Hits Delhi Market",
      "subheadline": "Emergency crews rush to scene",
      "top_tag": "BREAKING",
      "left_panel": "AI anchor in studio",
      "right_panel": "Source article image showing the incident",
      "source_image_url": "https://example.com/image.jpg",
      "ai_support_visual_prompt": null,
      "transition": "cut"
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
        visual_data = json.loads(raw)
        visual_segments = visual_data["visual_segments"]

        print(f"✅ Visuals planned for {len(visual_segments)} segments")

        # Merge narration segments with visual segments
        final_segments = []
        for seg in segments:
            seg_id = seg["segment_id"]
            # Find matching visual segment
            visual = next(
                (v for v in visual_segments if v["segment_id"] == seg_id),
                None
            )
            if visual:
                merged = {**seg, **visual}
                final_segments.append(merged)
            else:
                final_segments.append(seg)

        print(f"✅ Merged {len(final_segments)} complete segments")
        return {**state, "final_segments": final_segments}

    except json.JSONDecodeError as e:
        print(f"❌ JSON parsing failed: {e}")
        print(f"Raw response: {raw[:500]}")
        return {**state, "final_segments": segments,
                "error": f"Visual JSON parse error: {e}"}