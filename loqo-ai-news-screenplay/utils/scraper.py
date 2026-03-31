import requests
from bs4 import BeautifulSoup

def scrape_article(url: str) -> dict:
    """
    Scrapes a news article from the given URL.
    Returns title, body text, source images, and source name.
    """
    try:
        # Use headers to mimic a real browser
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
        }

        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, "html.parser")

        # Extract title
        title = ""
        if soup.find("h1"):
            title = soup.find("h1").get_text(strip=True)
        elif soup.find("title"):
            title = soup.find("title").get_text(strip=True)

        # Extract body text
        paragraphs = soup.find_all("p")
        body = " ".join([p.get_text(strip=True) for p in paragraphs])
        body = body[:5000]

        # Extract images
        images = []
        for img in soup.find_all("img", src=True):
            src = img["src"]
            if src.startswith("http") and any(
                ext in src.lower() for ext in [".jpg", ".jpeg", ".png", ".webp"]
            ):
                images.append(src)

        images = list(dict.fromkeys(images))[:5]
        top_image = images[0] if images else None

        # Get source/domain name
        source = url.split("/")[2].replace("www.", "")

        if not body or len(body) < 100:
            return {
                "url": url,
                "title": "Failed to extract",
                "body": "Failed to extract article content",
                "source": "unknown",
                "top_image": None,
                "images": [],
                "status": "error: Could not extract article body"
            }

        print(f"✅ Article scraped: {title[:60]}...")
        print(f"✅ Body length: {len(body)} characters")
        print(f"✅ Images found: {len(images)}")

        return {
            "url": url,
            "title": title,
            "body": body,
            "source": source,
            "top_image": top_image,
            "images": images,
            "status": "success"
        }

    except Exception as e:
        return {
            "url": url,
            "title": "Failed to extract",
            "body": "Failed to extract article content",
            "source": "unknown",
            "top_image": None,
            "images": [],
            "status": f"error: {str(e)}"
        }