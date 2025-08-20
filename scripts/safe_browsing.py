import os
import requests
import json
from datetime import datetime

# 🔹 Replace this with your actual API key (Avoid sharing it publicly!)
API_KEY = "AIzaSyBKtgJYMmZy3Rjvnf0PgdyRQGNXU_AJXrg"

# 🔹 Google Safe Browsing API Endpoint
SAFE_BROWSING_URL = "https://safebrowsing.googleapis.com/v4/threatMatches:find"

def check_url_google_safe_browsing(url):
    """Check URL safety using Google Safe Browsing API."""

    if not url.startswith("http"):
        url = "http://" + url  # ✅ Ensure the URL is properly formatted

    payload = {
        "client": {"clientId": "phishing-detector", "clientVersion": "1.0"},
        "threatInfo": {
            "threatTypes": ["MALWARE", "SOCIAL_ENGINEERING"],
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": url}]
        }
    }

    try:
        response = requests.post(f"{SAFE_BROWSING_URL}?key={API_KEY}", json=payload)
        response.raise_for_status()  # ✅ Raise error for bad responses (4xx, 5xx)

        result = response.json()
        print(f"✅ API Response: {result}")  # Debugging Line

        if "matches" in result:
            save_threat_report(url, result)
            return "Unsafe (Phishing/Malware Detected)"
        return "Safe"

    except requests.exceptions.RequestException as e:
        print(f"❌ API Request Failed: {e}")
        return "Error: API request failed"

def save_threat_report(url, result):
    """Save a detailed threat report for unsafe URLs."""
    report = {
        "url": url,
        "checked_at": str(datetime.now()),
        "details": result
    }
    
    # ✅ Create a safe filename for the report
    filename = f"threat_reports/{url.replace('://', '_').replace('/', '_')}.json"
    
    # ✅ Ensure the directory exists
    os.makedirs("threat_reports", exist_ok=True)

    # ✅ Save report as JSON
    with open(filename, "w") as f:
        json.dump(report, f, indent=4)

    print(f"📁 Threat report saved: {filename}")

# Example Usage (Uncomment to Test)
print(check_url_google_safe_browsing("http://malware.testing.google.test/testing/malware/"))
