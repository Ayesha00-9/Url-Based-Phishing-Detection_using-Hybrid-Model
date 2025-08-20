import requests
from bs4 import BeautifulSoup
import re

def fetch_page_source(url):
    """Fetch HTML content of the webpage."""
    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        return response.text
    except requests.exceptions.RequestException:
        return None

def extract_meta_tags(html):
    """Extract metadata from HTML."""
    soup = BeautifulSoup(html, "lxml")
    meta_tags = {tag["name"]: tag["content"] for tag in soup.find_all("meta") if tag.get("name")}
    return meta_tags

def detect_javascript_redirections(html):
    """Detect JavaScript-based redirections."""
    redirect_patterns = [
        r"window\.location\s*=\s*['\"](.*?)['\"]",
        r"window\.location\.href\s*=\s*['\"](.*?)['\"]",
        r"window\.navigate\s*(['\"](.*?)['\"])",
        r"setTimeout\s*\(\s*['\"]location\.href=['\"](.*?)['\"]",
    ]
    matches = [match for pattern in redirect_patterns for match in re.findall(pattern, html)]
    return matches if matches else "No suspicious redirects detected"

def detect_hidden_elements(html):
    """Detect elements hidden via CSS or JS."""
    soup = BeautifulSoup(html, "lxml")
    hidden_elements = soup.select("[style*='display:none'], [style*='visibility:hidden']")
    return len(hidden_elements) > 0

def analyze_webpage(url):
    """Run all webpage content analysis functions."""
    html = fetch_page_source(url)
    if not html:
        return {"error": "Could not retrieve webpage"}

    meta_data = extract_meta_tags(html)
    js_redirects = detect_javascript_redirections(html)
    hidden_elements = detect_hidden_elements(html)

    return {
        "meta_tags": meta_data,
        "js_redirects": js_redirects,
        "hidden_elements_detected": hidden_elements
    }
