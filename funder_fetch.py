"""
funder_fetch.py — Pulls readable text from a funder's guidelines/priorities
page, for the user to review and edit before analysis.

Deliberately does NOT feed straight into analysis. Fetched page text is
noisy (nav menus, cookie banners, footers) and some sites are JS-rendered
and won't return useful content to a simple GET request at all. Surfacing
the fetched text in an editable box — rather than trusting it blindly —
keeps a human in the loop and keeps the live demo resilient: if a fetch
fails or returns junk, the user can still just paste text manually.
"""

import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; PEASFunderFitPrototype/1.0)"
}

MAX_CHARS = 8000  # keep it bounded — this goes into an LLM prompt downstream


def fetch_funder_page_text(url: str, timeout: int = 10) -> str:
    """
    Fetch a URL and return cleaned, readable text.
    Raises requests.RequestException or ValueError on failure — caller
    is expected to catch and show a friendly message, not crash the app.
    """
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")

    # Strip elements that are never useful signal for "funder priorities"
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg", "form"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]  # drop blank lines
    cleaned = "\n".join(lines)

    if not cleaned.strip():
        raise ValueError(
            "No readable text found on that page — it may be JavaScript-rendered. "
            "Paste the guidelines text manually instead."
        )

    if len(cleaned) > MAX_CHARS:
        cleaned = cleaned[:MAX_CHARS] + "\n\n[...truncated...]"

    return cleaned
