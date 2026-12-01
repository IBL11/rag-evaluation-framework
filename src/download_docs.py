"""
Day 2: Download a collection of public documents (Wikipedia articles about space missions).

What it does:
  1. For each title, asks Wikipedia for the revision id (latest, or the last one before a date)
  2. Downloads that revision's HTML
  3. Cleans it into plain text (removes tables, references, menus)
  4. Saves everything to data/raw/docs.jsonl, one document per line

Run from the project folder:
  python src\\download_docs.py
"""

import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

API_URL = "https://en.wikipedia.org/w/api.php"
# Wikipedia asks scripts to say who they are. You may add your GitHub repo URL inside the brackets.
HEADERS = {"User-Agent": "rag-evaluation-framework/0.1 (student learning project)"}
PAUSE_SECONDS = 2      # wait between articles so Wikipedia doesn't block us
MAX_RETRIES = 5
OUT_FILE = Path("data/raw/docs.jsonl")

# ---- 1. Which documents we want -------------------------------------------

TITLES = [
    # Early space age and Apollo
    "Sputnik 1", "Vostok 1", "Apollo 8", "Apollo 11", "Apollo 13", "Apollo 17",
    # Space stations and shuttle
    "Skylab", "Mir", "International Space Station",
    "Space Shuttle Challenger disaster", "Space Shuttle Columbia disaster",
    # Outer planets and beyond
    "Pioneer 10", "Pioneer 11", "Voyager 1", "Voyager 2", "Galileo (spacecraft)",
    "Cassini–Huygens", "Juno (spacecraft)", "New Horizons",
    # Telescopes
    "Hubble Space Telescope", "James Webb Space Telescope", "Kepler space telescope",
    "Spitzer Space Telescope", "Chandra X-ray Observatory", "Gaia (spacecraft)",
    # Mars
    "Viking 1", "Mars Pathfinder", "Spirit (rover)", "Opportunity (rover)",
    "Curiosity (rover)", "Perseverance (rover)", "Ingenuity (helicopter)",
    "Mars Reconnaissance Orbiter", "MAVEN", "Mars Orbiter Mission", "Tianwen-1",
    # Moon
    "Chandrayaan-1", "Chandrayaan-2", "Chandrayaan-3", "Chang'e 4", "Chang'e 5", "Artemis I",
    # Sun, inner planets, small bodies
    "Parker Solar Probe", "MESSENGER", "BepiColombo", "Rosetta (spacecraft)",
    "Philae (spacecraft)", "Hayabusa2", "OSIRIS-REx", "Dawn (spacecraft)",
    "Double Asteroid Redirection Test", "Lucy (spacecraft)",
]

# Older versions of some articles. Facts changed over time (distances, flight counts,
# launch dates), so old vs new versions give us REAL conflicting information.
OLD_REVISIONS = [
    ("Voyager 1", "2015-01-01"),
    ("International Space Station", "2015-01-01"),
    ("Curiosity (rover)", "2015-01-01"),
    ("James Webb Space Telescope", "2019-01-01"),
    ("Parker Solar Probe", "2019-01-01"),
    ("Perseverance (rover)", "2020-06-01"),
    ("Ingenuity (helicopter)", "2021-06-01"),
    ("Chandrayaan-3", "2023-08-01"),
]

# Sections after these headings are not article content
STOP_HEADINGS = {
    "see also", "references", "notes", "external links", "further reading",
    "bibliography", "citations", "sources", "gallery", "footnotes",
}

# ---- 2. Talking to Wikipedia ----------------------------------------------

session = requests.Session()
session.headers.update(HEADERS)


def api_get(params, timeout=60):
    """Call the Wikipedia API. If Wikipedia says "slow down" (429) or has a hiccup (5xx),
    wait and try again instead of crashing."""
    for attempt in range(1, MAX_RETRIES + 1):
        r = session.get(API_URL, params=params, timeout=timeout)
        is_json = "json" in r.headers.get("Content-Type", "")
        if r.status_code == 200 and is_json:
            data = r.json()
            if "error" in data:
                raise ValueError(data["error"].get("info", data["error"]))
            return data
        retry_after = r.headers.get("Retry-After", "")
        wait = int(retry_after) if retry_after.isdigit() else 10 * attempt
        print(f"    HTTP {r.status_code} from Wikipedia, waiting {wait}s (try {attempt}/{MAX_RETRIES})")
        time.sleep(wait)
    raise RuntimeError(f"Gave up after {MAX_RETRIES} tries: HTTP {r.status_code} {r.text[:150]!r}")


def get_revision(title, before_date=None):
    """Return (revision_id, timestamp, canonical_title). Latest revision, or the last one before a date."""
    params = {
        "action": "query", "prop": "revisions", "titles": title, "redirects": 1,
        "rvprop": "ids|timestamp", "rvlimit": 1,
        "format": "json", "formatversion": 2,
    }
    if before_date:
        params["rvstart"] = before_date + "T00:00:00Z"
        params["rvdir"] = "older"  # walk backwards in time from that date
    data = api_get(params, timeout=30)
    page = data["query"]["pages"][0]
    if "missing" in page:
        raise ValueError(f"Page not found: {title}")
    rev = page["revisions"][0]
    return rev["revid"], rev["timestamp"], page["title"]


def get_html(revision_id):
    """Download the rendered HTML of one specific revision."""
    params = {
        "action": "parse", "oldid": revision_id, "prop": "text",
        "format": "json", "formatversion": 2,
    }
    data = api_get(params)
    return data["parse"]["text"]


# ---- 3. Cleaning HTML into plain text -------------------------------------

def clean_html(html):
    soup = BeautifulSoup(html, "html.parser")
    root = soup.find("div", class_="mw-parser-output") or soup

    # Remove parts that are not readable article text
    junk = [
        "table", "style", "script", "figure", "math", "sup.reference",
        "span.mw-editsection", "div.navbox", "div.reflist", "ol.references",
        "div.hatnote", "div.thumb", "div.toc", "div.shortdescription", ".mw-empty-elt",
    ]
    for selector in junk:
        for tag in root.select(selector):
            tag.decompose()

    lines = []
    for el in root.find_all(["h2", "h3", "h4", "p", "li"]):
        text = el.get_text(" ", strip=True)
        if not text:
            continue
        if el.name in ("h2", "h3", "h4"):
            if text.lower() in STOP_HEADINGS:
                break  # everything after this is references/links
            lines.append("\n## " + text)  # keep headings: useful for chunking later
        else:
            lines.append(text)

    text = "\n".join(lines)
    text = re.sub(r"\[(\d+|[a-z]|citation needed|edit|note \d+)\]", "", text)  # leftover [1], [a]
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ([,.;:)])", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def make_doc_id(title, old_date=None):
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return f"{slug}__rev{old_date[:4]}" if old_date else slug


# ---- 4. Main --------------------------------------------------------------

def download(title, old_date=None):
    revid, timestamp, canonical = get_revision(title, old_date)
    text = clean_html(get_html(revid))
    return {
        "doc_id": make_doc_id(canonical, old_date),
        "title": canonical,
        "source": f"https://en.wikipedia.org/w/index.php?oldid={revid}",
        "revision_id": revid,
        "revision_date": timestamp[:10],
        "is_old_revision": old_date is not None,
        "text": text,
    }


def load_existing():
    """Read documents we already downloaded, so a re-run only fetches the missing ones."""
    if not OUT_FILE.exists():
        return {}
    with OUT_FILE.open(encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]
    return {d["doc_id"]: d for d in docs}


def save(docs_by_id):
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for doc in docs_by_id.values():
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")


def main():
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(t, None) for t in TITLES] + OLD_REVISIONS
    docs_by_id = load_existing()
    failed = []
    if docs_by_id:
        print(f"Found {len(docs_by_id)} documents already saved; skipping those.")

    for i, (title, old_date) in enumerate(jobs, 1):
        label = f"{title} (before {old_date})" if old_date else title
        if make_doc_id(title, old_date) in docs_by_id:
            print(f"[{i}/{len(jobs)}] SKIP {label} (already saved)")
            continue
        try:
            doc = download(title, old_date)
            docs_by_id[doc["doc_id"]] = doc
            save(docs_by_id)  # save after every article, so nothing is lost if it stops
            print(f"[{i}/{len(jobs)}] OK   {label}: {len(doc['text'].split()):,} words")
        except Exception as e:
            failed.append(label)
            print(f"[{i}/{len(jobs)}] FAIL {label}: {e}")
        time.sleep(PAUSE_SECONDS)  # be polite to Wikipedia's servers

    docs = list(docs_by_id.values())
    total_words = sum(len(d["text"].split()) for d in docs)
    print(f"\nSaved {len(docs)} documents ({total_words:,} words) to {OUT_FILE}")
    if failed:
        print("Failed:", ", ".join(failed))
        print("Just run the script again later: it skips what is already saved.")


if __name__ == "__main__":
    main()
