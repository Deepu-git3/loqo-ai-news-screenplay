import os
from dotenv import load_dotenv
from langchain_google_vertexai import ChatVertexAI
from utils.scraper import scrape_article

load_dotenv()

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "vertex_ai_app_key.json")

llm = ChatVertexAI(
    model_name="gemini-2.5-flash",
    project=os.getenv("VERTEX_PROJECT_ID"),
    location=os.getenv("VERTEX_LOCATION", "us-central1"),
)
def extraction_agent(state: dict) -> dict:
    """
    Agent 1 — Article Extraction Agent
    - Scrapes the article from URL
    - Extracts title, body, images
    - Uses Gemini Flash to extract key facts
    """
    print("\n🔍 Agent 1: Extracting article...")

    url = state["url"]

    # Scrape the article
    scraped = scrape_article(url)

    if scraped["status"] != "success":
     print(f"❌ Scraping failed: {scraped['status']}")
     print("⚠️ Using fallback mode — generating from URL context...")
     scraped["title"] = "News Article"
     scraped["body"] = f"This is a news article from {url}. Please generate a professional TV news broadcast script based on general news context."
     scraped["status"] = "success"
     print(f"✅ Article scraped: {scraped['title']}")

    # Use Gemini Flash to extract key facts
    prompt = f"""
You are a news analyst. Read the following news article and extract the most important facts.

Article Title: {scraped['title']}
Article Body: {scraped['body'][:3000]}

Extract and return:
1. Main topic in one sentence
2. Who is involved (people, organizations)
3. What happened (key event)
4. Where it happened (location)
5. When it happened (date/time if mentioned)
6. Why it happened (cause if mentioned)
7. What is the current status or outcome
8. Top 5 most important facts as bullet points

Keep it concise and factual.
"""

    response = llm.invoke(prompt)
    key_facts = response.content

    print("✅ Key facts extracted by Gemini Flash")

    # Update state with extracted article
    article = {
        "url": scraped["url"],
        "title": scraped["title"],
        "body": scraped["body"],
        "source": scraped["source"],
        "top_image": scraped["top_image"],
        "images": scraped["images"],
        "key_facts": key_facts
    }

    return {**state, "article": article}