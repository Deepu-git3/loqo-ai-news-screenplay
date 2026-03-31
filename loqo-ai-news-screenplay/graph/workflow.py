import os
from typing import TypedDict, List, Optional
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langfuse import observe
from agents.extraction_agent import extraction_agent
from agents.editor_agent import editor_agent
from agents.visual_agent import visual_agent
from agents.qa_agent import qa_agent

load_dotenv()

os.environ["LANGFUSE_PUBLIC_KEY"] = os.getenv("LANGFUSE_PUBLIC_KEY", "")
os.environ["LANGFUSE_SECRET_KEY"] = os.getenv("LANGFUSE_SECRET_KEY", "")
os.environ["LANGFUSE_HOST"] = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

# ── State Definition ──────────────────────────────────────────
class GraphState(TypedDict, total=False):
    url: str
    article: dict
    segments: list
    final_segments: list
    total_duration_sec: int
    qa_scores: dict
    qa_average: float
    qa_passed: bool
    qa_feedback: dict
    retry_target: Optional[str]
    retry_count: int
    overall_feedback: str
    error: str
    final_screenplay: dict

# ── Agent Node Wrappers with LangFuse Tracking ────────────────
@observe(name="extraction_agent")
def run_extraction(state: GraphState) -> GraphState:
    return extraction_agent(state)

@observe(name="editor_agent")
def run_editor(state: GraphState) -> GraphState:
    return editor_agent(state)

@observe(name="visual_agent")
def run_visual(state: GraphState) -> GraphState:
    return visual_agent(state)

@observe(name="qa_agent")
def run_qa(state: GraphState) -> GraphState:
    return qa_agent(state)

# ── Conditional Edge Logic ────────────────────────────────────
def decide_after_qa(state: GraphState) -> str:
    retry_count = state.get("retry_count", 0)
    qa_passed = state.get("qa_passed", False)
    retry_target = state.get("retry_target", None)

    if qa_passed:
        print("\n✅ QA Passed! Moving to final output...")
        return "finalize"

    if retry_count >= 3:
        print(f"\n⚠️ Max retries ({retry_count}) reached. Forcing finalize...")
        return "finalize"

    print(f"\n🔄 Retry #{retry_count + 1} — Target: {retry_target}")

    if retry_target == "editor":
        return "retry_editor"
    elif retry_target == "visual":
        return "retry_visual"
    elif retry_target == "both":
        return "retry_editor"
    else:
        return "finalize"

def decide_after_retry(state: GraphState) -> str:
    retry_target = state.get("retry_target", "editor")
    if retry_target in ["editor", "both"]:
        return "editor"
    return "visual"

def increment_retry(state: GraphState) -> GraphState:
    return {**state, "retry_count": state.get("retry_count", 0) + 1}

def finalize_output(state: GraphState) -> GraphState:
    print("\n Finalizing screenplay output...")
    article = state["article"]
    segments = state.get("final_segments", [])
    total_duration = state.get("total_duration_sec", 90)

    screenplay = {
        "article_url": article["url"],
        "source_title": article["title"],
        "video_duration_sec": total_duration,
        "segments": segments
    }

    return {**state, "final_screenplay": screenplay}

# ── Build LangGraph Workflow ──────────────────────────────────
def build_workflow():
    workflow = StateGraph(GraphState)

    workflow.add_node("extraction", run_extraction)
    workflow.add_node("editor", run_editor)
    workflow.add_node("visual", run_visual)
    workflow.add_node("qa", run_qa)
    workflow.add_node("finalize", finalize_output)
    workflow.add_node("increment_retry", increment_retry)

    workflow.set_entry_point("extraction")
    workflow.add_edge("extraction", "editor")
    workflow.add_edge("editor", "visual")
    workflow.add_edge("visual", "qa")

    workflow.add_conditional_edges(
        "qa",
        decide_after_qa,
        {
            "finalize": "finalize",
            "retry_editor": "increment_retry",
            "retry_visual": "increment_retry",
        }
    )

    workflow.add_conditional_edges(
        "increment_retry",
        decide_after_retry,
        {
            "editor": "editor",
            "visual": "visual"
        }
    )

    workflow.add_edge("finalize", END)

    return workflow.compile()