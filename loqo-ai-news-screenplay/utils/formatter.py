import json

def format_screenplay_text(screenplay: dict) -> str:
    """
    Converts the structured JSON screenplay into
    a human-readable TV broadcast screenplay format.
    """
    lines = []

    lines.append("=" * 60)
    lines.append("LOQO AI — TV NEWS BROADCAST SCREENPLAY")
    lines.append("=" * 60)
    lines.append(f"Article  : {screenplay.get('article_url', '')}")
    lines.append(f"Title    : {screenplay.get('source_title', '')}")
    lines.append(f"Duration : {screenplay.get('video_duration_sec', '')} seconds")
    lines.append("=" * 60)
    lines.append("")

    for seg in screenplay.get("segments", []):
        lines.append(f"SEGMENT {seg['segment_id']}  [{seg['start_time']} → {seg['end_time']}]")
        lines.append(f"Layout     : {seg.get('layout', '')}")
        lines.append(f"Tag        : {seg.get('top_tag', '')}")
        lines.append(f"Headline   : {seg.get('main_headline', '')}")
        lines.append(f"Subheadline: {seg.get('subheadline', '')}")
        lines.append(f"Narration  : {seg.get('anchor_narration', '')}")
        lines.append(f"Left Panel : {seg.get('left_panel', '')}")
        lines.append(f"Right Panel: {seg.get('right_panel', '')}")

        if seg.get("source_image_url"):
            lines.append(f"Image URL  : {seg.get('source_image_url')}")

        if seg.get("ai_support_visual_prompt"):
            lines.append(f"AI Prompt  : {seg.get('ai_support_visual_prompt')}")

        lines.append(f"Transition : {seg.get('transition', '')}")
        lines.append("-" * 60)
        lines.append("")

    return "\n".join(lines)


def save_outputs(screenplay: dict, output_dir: str = "output"):
    """
    Saves the final screenplay in both JSON and
    human-readable text format to the output folder.
    """
    # Save JSON
    json_path = f"{output_dir}/screenplay.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(screenplay, f, indent=2, ensure_ascii=False)

    # Save human-readable screenplay
    text_path = f"{output_dir}/screenplay.txt"
    with open(text_path, "w", encoding="utf-8") as f:
        f.write(format_screenplay_text(screenplay))

    print(f"✅ JSON saved     → {json_path}")
    print(f"✅ Screenplay saved → {text_path}")

    return json_path, text_path