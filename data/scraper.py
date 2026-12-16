"""
Policy-page scraper for the Track 2 Legal & Policy Compliance Assistant.

Downloads public Terms of Service / Privacy / Refund / Warranty pages, strips the
HTML boilerplate (nav bars, cookie banners, scripts, footers) and splits every page
into its *sections* using the page's own headings (h1-h4).  The result is written as a
single dated JSON snapshot so that every later phase is reproducible even if a site
changes its text or starts blocking scrapers.

Snapshot format
---------------
{
  "scraped_at": "2026-12-16T10:00:00Z",
  "documents": [
     {"doc_id": "steam_refunds", "company": "Steam", "policy_type": "refund",
      "title": "Steam Refunds", "url": "https://...",
      "sections": [{"section_id": "s01", "heading": "...", "text": "..."}, ...]},
     ...
  ]
}

Usage (also wrapped by 00_scrape_policies.ipynb):
    python data/scraper.py --out data/snapshot/policies_snapshot.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

# ---------------------------------------------------------------------------
# 1. Sources.  policy_type is one of: refund | warranty | privacy | tos
# ---------------------------------------------------------------------------
@dataclass
class Source:
    doc_id: str
    company: str
    policy_type: str
    title: str
    url: str


SOURCES: list[Source] = [
    # --- Refund / returns -------------------------------------------------
    Source("steam_refunds", "Steam", "refund", "Steam Refunds",
           "https://store.steampowered.com/steam_refunds/"),
    Source("apple_sales_refunds", "Apple", "refund", "Apple Store Sales and Refund Policy",
           "https://www.apple.com/shop/help/sales_refunds"),
    Source("ikea_return_policy", "IKEA", "refund", "IKEA Return Policy",
           "https://www.ikea.com/us/en/customer-service/returns-claims/return-policy/"),
    Source("epic_refund_policy", "Epic Games", "refund", "Epic Games Store Refund Policy",
           "https://www.epicgames.com/site/en-US/epic-games-store-refund-policy"),
    Source("adobe_subscription_terms", "Adobe", "refund", "Adobe Subscription and Cancellation Terms",
           "https://www.adobe.com/legal/subscription-terms.html"),
    # --- Warranty -----------------------------------------------------------
    Source("apple_limited_warranty", "Apple", "warranty", "Apple One (1) Year Limited Warranty",
           "https://www.apple.com/legal/warranty/products/ios-warranty-document-us.html"),
    Source("patagonia_ironclad", "Patagonia", "warranty", "Patagonia Ironclad Guarantee",
           "https://www.patagonia.com/ironclad-guarantee/"),
    # --- Terms of service ---------------------------------------------------
    Source("steam_subscriber_agreement", "Steam", "tos", "Steam Subscriber Agreement",
           "https://store.steampowered.com/subscriber_agreement/"),
    Source("netflix_terms", "Netflix", "tos", "Netflix Terms of Use",
           "https://help.netflix.com/legal/termsofuse"),
    Source("spotify_terms", "Spotify", "tos", "Spotify Terms of Use",
           "https://www.spotify.com/us/legal/end-user-agreement/"),
    Source("google_terms", "Google", "tos", "Google Terms of Service",
           "https://policies.google.com/terms?hl=en-US"),
    Source("microsoft_services_agreement", "Microsoft", "tos", "Microsoft Services Agreement",
           "https://www.microsoft.com/en-us/servicesagreement"),
    Source("dropbox_terms", "Dropbox", "tos", "Dropbox Terms of Service",
           "https://www.dropbox.com/terms"),
    Source("github_terms", "GitHub", "tos", "GitHub Terms of Service",
           "https://docs.github.com/en/site-policy/github-terms/github-terms-of-service"),
    Source("discord_terms", "Discord", "tos", "Discord Terms of Service",
           "https://discord.com/terms"),
    Source("reddit_user_agreement", "Reddit", "tos", "Reddit User Agreement",
           "https://www.redditinc.com/policies/user-agreement"),
    Source("etsy_terms", "Etsy", "tos", "Etsy Terms of Use",
           "https://www.etsy.com/legal/terms-of-use"),
    Source("shopify_terms", "Shopify", "tos", "Shopify Terms of Service",
           "https://www.shopify.com/legal/terms"),
    Source("mozilla_firefox_terms", "Mozilla", "tos", "Firefox Terms of Use",
           "https://www.mozilla.org/en-US/about/legal/terms/firefox/"),
    # --- Privacy ------------------------------------------------------------
    Source("netflix_privacy", "Netflix", "privacy", "Netflix Privacy Statement",
           "https://help.netflix.com/legal/privacy"),
    Source("spotify_privacy", "Spotify", "privacy", "Spotify Privacy Policy",
           "https://www.spotify.com/us/legal/privacy-policy/"),
    Source("google_privacy", "Google", "privacy", "Google Privacy Policy",
           "https://policies.google.com/privacy?hl=en-US"),
    Source("dropbox_privacy", "Dropbox", "privacy", "Dropbox Privacy Policy",
           "https://www.dropbox.com/privacy"),
    Source("github_privacy", "GitHub", "privacy", "GitHub General Privacy Statement",
           "https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement"),
    Source("discord_privacy", "Discord", "privacy", "Discord Privacy Policy",
           "https://discord.com/privacy"),
    Source("apple_privacy", "Apple", "privacy", "Apple Privacy Policy",
           "https://www.apple.com/legal/privacy/en-ww/"),
]

HEADERS = {
    # A normal desktop browser UA: several sites return 403 to python-requests.
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept-Language": "en-US,en;q=0.9",
}

# Tags that never contain policy text.
BOILERPLATE_TAGS = ["script", "style", "noscript", "svg", "nav", "header", "footer",
                    "form", "button", "iframe", "aside", "template"]
# class/id fragments that mark cookie banners, menus, share widgets, ...
BOILERPLATE_HINTS = re.compile(
    r"cookie|consent|banner|navbar|nav-|menu|breadcrumb|footer|header|share|social|"
    r"newsletter|skip-link|sidebar|toc|table-of-contents|modal|popup|promo", re.I)

HEADING_TAGS = ["h1", "h2", "h3", "h4"]
BLOCK_TAGS = ["p", "li", "td", "dd", "blockquote", "pre"]


# ---------------------------------------------------------------------------
# 2. Cleaning helpers
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Normalise whitespace and strip common HTML-to-text artifacts."""
    text = text.replace("\xa0", " ").replace("​", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_boilerplate(soup: BeautifulSoup) -> None:
    for tag in soup(BOILERPLATE_TAGS):
        tag.decompose()
    total_chars = len(soup.get_text(" ", strip=True))
    for tag in list(soup.find_all(True)):
        if getattr(tag, "decomposed", False):  # already removed with its parent
            continue
        attrs = getattr(tag, "attrs", None) or {}
        ident = " ".join([attrs.get("id", "") or ""] + list(attrs.get("class", []) or []))
        role = attrs.get("role", "")
        if (ident and BOILERPLATE_HINTS.search(ident)) or role in ("navigation", "banner", "contentinfo"):
            # Keep elements that obviously hold the main content, and big wrappers whose class only
            # happens to contain a hint word (e.g. Steam's <div class="responsive_page_frame with_header">).
            if tag.name in ("main", "article", "body"):
                continue
            if len(tag.get_text(" ", strip=True)) > max(2000, 0.3 * total_chars):
                continue
            tag.decompose()


def _main_container(soup: BeautifulSoup) -> Tag:
    """Pick the element that most likely contains the policy text."""
    for selector in ["main", "article", "[role=main]", "#main", "#content", ".content"]:
        node = soup.select_one(selector)
        if node and len(node.get_text(" ", strip=True)) > 1500:
            return node
    return soup.body or soup


def split_into_sections(container: Tag, min_chars: int = 80) -> list[dict]:
    """Walk the DOM in document order and start a new section at every heading."""
    sections: list[dict] = []
    current = {"heading": "Introduction", "parts": []}

    def flush():
        text = clean_text("\n".join(current["parts"]))
        if len(text) >= min_chars:
            sections.append({"heading": current["heading"], "text": text})

    for node in container.descendants:
        if not isinstance(node, Tag):
            continue
        if node.name in HEADING_TAGS:
            heading = clean_text(node.get_text(" ", strip=True))
            if heading:
                flush()
                current = {"heading": heading[:150], "parts": []}
        elif node.name in BLOCK_TAGS:
            # Only take the innermost block so nested <li><p> is not duplicated.
            if node.find(BLOCK_TAGS):
                continue
            txt = clean_text(node.get_text(" ", strip=True))
            if len(txt) > 2:
                current["parts"].append(txt)
    flush()

    # Pages without proper <p> markup: fall back to raw text split on blank lines.
    if not sections:
        raw = clean_text(container.get_text("\n", strip=True))
        if raw:
            sections.append({"heading": "Full text", "text": raw})

    # Merge tiny sections into the previous one (e.g. "1." headings followed by 1 line).
    merged: list[dict] = []
    for sec in sections:
        if merged and len(sec["text"]) < 200:
            merged[-1]["text"] += "\n" + sec["heading"] + ": " + sec["text"]
        else:
            merged.append(sec)
    for i, sec in enumerate(merged, 1):
        sec["section_id"] = f"s{i:02d}"
    return [{"section_id": s["section_id"], "heading": s["heading"], "text": s["text"]} for s in merged]


# Sections that are page chrome or archived copies of the same policy (found by inspecting the snapshot).
DROP_SECTIONS = {"apple_limited_warranty": {"View Warranty version"}}

NUMBERED_HEADING = re.compile(r"^(\d+(\.\d+)*\.?|[A-Z]\.)\s+[A-Z][^.!?]{2,90}$")


def _join_wrapped_lines(lines: list[str]) -> list[str]:
    """Re-join hard-wrapped lines (some pages put a <br> inside sentences): a line that does not end
    with punctuation followed by one starting in lower case is the same sentence."""
    out: list[str] = []
    for line in lines:
        if out and not re.search(r"[.!?:;)\]\"”]$", out[-1]) and re.match(r"^[a-z0-9(“\"]", line):
            out[-1] += " " + line
        else:
            out.append(line)
    return out


def postprocess_sections(sections: list[dict], doc_id: str = "") -> list[dict]:
    """1) Drop paragraphs already seen earlier in the same document.  Some pages (e.g. Apple's warranty)
          embed every country/version of the text in hidden tabs, which would otherwise repeat each clause.
       2) Pages that came out as 1-2 giant sections (no <h*> markup) are re-split on numbered heading lines
          such as "2. Subscription Terms"."""
    seen, out = set(), []
    for sec in sections:
        if sec["heading"] in DROP_SECTIONS.get(doc_id, ()):
            continue
        keep = []
        for line in _join_wrapped_lines(sec["text"].split("\n")):
            key = re.sub(r"\W+", " ", line.lower()).strip()
            if len(key) > 40 and key in seen:
                continue
            seen.add(key)
            keep.append(line)
        text = "\n".join(keep).strip()
        if len(text) >= 80:
            out.append({"heading": sec["heading"], "text": text})
    if len(out) <= 2:
        resplit = []
        for sec in out:
            cur = {"heading": sec["heading"], "lines": []}
            for line in sec["text"].split("\n"):
                if NUMBERED_HEADING.match(line.strip()) and len(line.split()) <= 10:
                    if cur["lines"]:
                        resplit.append({"heading": cur["heading"], "text": "\n".join(cur["lines"])})
                    cur = {"heading": line.strip(), "lines": []}
                else:
                    cur["lines"].append(line)
            if cur["lines"]:
                resplit.append({"heading": cur["heading"], "text": "\n".join(cur["lines"])})
        out = [r for r in resplit if len(r["text"]) >= 80]
    return [{"section_id": f"s{i:02d}", "heading": sec["heading"], "text": sec["text"]}
            for i, sec in enumerate(out, 1)]


def parse_html(html: str, doc_id: str = "") -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    _strip_boilerplate(soup)
    return postprocess_sections(split_into_sections(_main_container(soup)), doc_id)


# ---------------------------------------------------------------------------
# 3. Fetching
# ---------------------------------------------------------------------------
def fetch(url: str, retries: int = 3, timeout: int = 30) -> str:
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            return r.text
        except Exception as err:  # noqa: BLE001 - report and retry any network error
            last_err = err
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {last_err}")


def scrape(sources: list[Source] = SOURCES, min_words: int = 300, verbose: bool = True) -> dict:
    documents, failures = [], []
    for src in sources:
        try:
            sections = parse_html(fetch(src.url), src.doc_id)
            n_words = sum(len(s["text"].split()) for s in sections)
            if n_words < min_words:
                raise RuntimeError(f"only {n_words} words extracted (page probably rendered by JavaScript)")
            documents.append({**src.__dict__, "sections": sections})
            if verbose:
                print(f"OK   {src.doc_id:32s} {len(sections):3d} sections {n_words:6d} words")
        except Exception as err:  # noqa: BLE001
            failures.append({"doc_id": src.doc_id, "url": src.url, "error": str(err)})
            if verbose:
                print(f"FAIL {src.doc_id:32s} {err}")
        time.sleep(1.0)  # be polite
    return {
        "scraped_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "documents": documents,
        "failures": failures,
    }


def load_snapshot(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/snapshot/policies_snapshot.json")
    ap.add_argument("--clean", default=None, help="re-run post-processing on an existing snapshot instead of scraping")
    args = ap.parse_args()
    if args.clean:
        snap = load_snapshot(args.clean)
        for doc in snap["documents"]:
            doc["sections"] = postprocess_sections(doc["sections"], doc["doc_id"])
    else:
        snap = scrape()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(snap, f, indent=1, ensure_ascii=False)
    print(f"\nSaved {len(snap['documents'])} documents to {args.out} "
          f"({len(snap['failures'])} failures)")


if __name__ == "__main__":
    main()
