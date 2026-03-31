import os
import json
from dotenv import load_dotenv
from graph.workflow import build_workflow
from utils.formatter import save_outputs

load_dotenv()

def run_pipeline(url: str):
    """
    Main function to run the full
    LOQO AI News Screenplay Pipeline
    """
    print("\n" + "=" * 60)
    print("   LOQO AI — News Screenplay Generator")
    print("=" * 60)
    print(f"📰 Input URL: {url}")
    print("=" * 60)

    # Initial state
    initial_state = {
        "url": url,
        "article": {},
        "segments": [],
        "final_segments": [],
        "total_duration_sec": 0,
        "qa_scores": {},
        "qa_average": 0.0,
        "qa_passed": False,
        "qa_feedback": {},
        "retry_target": None,
        "retry_count": 0,
        "overall_feedback": "",
        "error": ""
    }

    # Build and run workflow
    app = build_workflow()
    final_state = app.invoke(initial_state)

    # Get final screenplay
    screenplay = final_state.get("final_screenplay", {})

    if not screenplay:
        print("\n❌ Pipeline failed to generate screenplay")
        return None

    # Save outputs
    print("\n💾 Saving outputs...")
    save_outputs(screenplay)

    # Print QA Summary
    print("\n" + "=" * 60)
    print("📊 FINAL QA SUMMARY")
    print("=" * 60)
    scores = final_state.get("qa_scores", {})
    for criterion, score in scores.items():
        bar = "█" * score + "░" * (5 - score)
        print(f"   {criterion:<25} {bar} {score}/5")
    print(f"\n   Average Score : {final_state.get('qa_average', 0)}/5")
    print(f"   QA Passed     : {final_state.get('qa_passed', False)}")
    print(f"   Total Retries : {final_state.get('retry_count', 0)}")
    print("=" * 60)

    # Print screenplay preview
    print("\n📺 SCREENPLAY PREVIEW (First 2 Segments)")
    print("=" * 60)
    for seg in screenplay.get("segments", [])[:2]:
        print(f"\nSegment {seg['segment_id']} [{seg['start_time']} → {seg['end_time']}]")
        print(f"Tag        : {seg.get('top_tag', '')}")
        print(f"Headline   : {seg.get('main_headline', '')}")
        print(f"Subheadline: {seg.get('subheadline', '')}")
        print(f"Narration  : {seg.get('anchor_narration', '')}")
        print(f"Transition : {seg.get('transition', '')}")

    print("\n✅ Full output saved in /output folder")
    print("   → output/screenplay.json")
    print("   → output/screenplay.txt")
    print("=" * 60)

    return screenplay

if __name__ == "__main__":
    # Test with a real news URL
    test_url = "https://en.wikipedia.org/wiki/2025_Pahalgam_attack"
    run_pipeline(test_url)