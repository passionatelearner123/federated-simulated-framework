import csv
import json
import os
import re
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote_plus, urljoin
import requests
import urllib3.util.connection as urllib3_cn
from bs4 import BeautifulSoup

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DIR = os.path.join(BASE_DIR, "raw_html")
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

QUERIES = [
    ("cervical cancer", 35),
    ("cervical screening smear", 15),
    ("colposcopy cervical", 15),
    ("LLETZ cervical", 12),
    ("brachytherapy cervical", 10),
    ("adenocarcinoma cervical", 10),
    ("hysterectomy cervical cancer", 12),
]


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def parse_thepatientstory_and_cruk() -> list[dict]:
    records = []

    # 1. The Patient Story index + 101 page
    tps_index_path = os.path.join(RAW_DIR, "thepatientstory_index.html")
    if os.path.exists(tps_index_path):
        with open(tps_index_path, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        for h4 in soup.find_all("h4"):
            title = clean_text(h4.get_text())
            if any(k in title.lower() for k in ["story", "experience", "cervical", "carcinoma", "adenocarcinoma"]):
                parent_li = h4.find_parent("li")
                full_txt = clean_text(parent_li.get_text()) if parent_li else title
                a = (parent_li.find("a", href=True) if parent_li else None) or h4.find_parent("a", href=True)
                link = urljoin("https://thepatientstory.com/patient-stories/cervical-cancer/", a["href"]) if a else "https://thepatientstory.com/patient-stories/cervical-cancer/"
                records.append({
                    "source_site": "thepatientstory.com",
                    "source_url": link,
                    "source_type": "scraped_real_story_summary",
                    "thread_title": title,
                    "forum_category": "Patient Story Index",
                    "post_role": "story_summary",
                    "text": full_txt,
                })

    tps_101_path = os.path.join(RAW_DIR, "stories", "thepatientstory_com_patient-stories_cervical-cancer_cervical-cancer.html")
    if os.path.exists(tps_101_path):
        with open(tps_101_path, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        main = soup.find("main") or soup
        seen_q = set()
        for el in main.find_all(["blockquote", "p"]):
            txt = clean_text(el.get_text())
            if len(txt) < 60 or txt in seen_q:
                continue
            if el.name == "blockquote" or "first symptom" in txt.lower() or "fatigue" in txt.lower() or "bleeding" in txt.lower():
                seen_q.add(txt)
                records.append({
                    "source_site": "thepatientstory.com",
                    "source_url": "https://thepatientstory.com/patient-stories/cervical-cancer/cervical-cancer/",
                    "source_type": "scraped_real_story_excerpt",
                    "thread_title": "Cervical Cancer 101: Patient Signs and Symptoms",
                    "forum_category": "Patient Story Quote",
                    "post_role": "patient_quote",
                    "text": txt,
                })

    # 2. Cancer Research UK Stories Hub + News Article
    cruk_index_path = os.path.join(RAW_DIR, "cruk_index.html")
    if os.path.exists(cruk_index_path):
        with open(cruk_index_path, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        main = soup.find("main") or soup
        for p in main.find_all("p"):
            txt = clean_text(p.get_text())
            if len(txt) >= 80 and any(name in txt for name in ["Tara", "Gem", "Pamela", "Nicola"]):
                records.append({
                    "source_site": "cancerresearchuk.org",
                    "source_url": "https://www.cancerresearchuk.org/our-research/our-research-by-cancer-type/our-research-into-cervical-cancer/cervical-cancer-patient-stories",
                    "source_type": "scraped_real_story",
                    "thread_title": "Cancer Research UK Cervical Cancer Patient Stories",
                    "forum_category": "Patient Stories",
                    "post_role": "story_paragraph",
                    "text": txt,
                })

    cruk_news_path = os.path.join(
        RAW_DIR,
        "stories",
        "news_cancerresearchuk_org_2024_06_19_cervical-screening-awareness-week-four-women-share-their-cervical-cancer-stories.html",
    )
    if os.path.exists(cruk_news_path):
        with open(cruk_news_path, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        main = soup.find("main") or soup.find("article") or soup
        current_section = "Four women share their cervical cancer stories"
        seen_p = set()
        for el in main.find_all(["h2", "h3", "p"]):
            txt = clean_text(el.get_text())
            if el.name in ("h2", "h3") and len(txt) > 3:
                current_section = txt
                continue
            if len(txt) >= 55 and txt not in seen_p:
                if any(bad in txt.lower() for bad in ["cookie", "subscribe", "registered charity", "privacy policy"]):
                    continue
                seen_p.add(txt)
                records.append({
                    "source_site": "news.cancerresearchuk.org",
                    "source_url": "https://news.cancerresearchuk.org/2024/06/19/cervical-screening-awareness-week-four-women-share-their-cervical-cancer-stories",
                    "source_type": "scraped_real_story",
                    "thread_title": current_section,
                    "forum_category": "Patient Stories",
                    "post_role": "story_paragraph",
                    "text": txt,
                })

    return records


def discover_cancerchat_threads() -> list[dict]:
    sess = make_session()
    threads = {}
    for query, max_pages in QUERIES:
        print(f"[Search] Query={query!r} (up to {max_pages} pages)")
        for p in range(1, max_pages + 1):
            url = f"https://cancerchat.cancerresearchuk.org/search?q={quote_plus(query)}&serp={p}"
            try:
                r = sess.get(url, timeout=15)
                if r.status_code != 200:
                    print(f"  page {p}: status {r.status_code}, stopping query")
                    break
                soup = BeautifulSoup(r.text, "html.parser")
                found_on_page = 0
                for a in soup.find_all("a", href=True):
                    href = a["href"]
                    if not href.startswith("https://cancerchat.cancerresearchuk.org/f/"):
                        continue
                    # Thread URLs look like /f/<category>/<id>/<slug> or /f/<category>/<id>/<slug>/<reply_id>
                    parts = href.replace("https://cancerchat.cancerresearchuk.org/f/", "").strip("/").split("/")
                    if len(parts) >= 3 and parts[1].isdigit():
                        canonical = f"https://cancerchat.cancerresearchuk.org/f/{parts[0]}/{parts[1]}/{parts[2]}"
                        title = clean_text(a.get_text())
                        if title.startswith("RE: "):
                            title = title[4:].strip()
                        if canonical not in threads:
                            threads[canonical] = {"url": canonical, "category_slug": parts[0], "title": title}
                        found_on_page += 1
                if found_on_page == 0:
                    print(f"  page {p}: 0 threads, stopping query")
                    break
                # Check if next page link exists
                has_next = any(f"serp={p+1}" in a["href"] for a in soup.find_all("a", href=True))
                if not has_next:
                    print(f"  page {p}: last page reached")
                    break
            except Exception as e:
                print(f"  page {p}: ERR {e}")
                break
            time.sleep(0.15)
        print(f"  Total unique threads discovered so far: {len(threads)}")
    return list(threads.values())


def fetch_and_parse_thread(item: dict) -> list[dict]:
    url = item["url"]
    sess = make_session()
    try:
        r = sess.get(url, timeout=15)
        if r.status_code != 200:
            return []
        soup = BeautifulSoup(r.text, "html.parser")
        h1s = [clean_text(h.get_text()) for h in soup.find_all("h1") if clean_text(h.get_text()) != "All Categories"]
        title = h1s[0] if h1s else item["title"]

        # Breadcrumb / category
        category = item["category_slug"].replace("-", " ").title()
        bc = soup.select(".breadcrumb a, nav.breadcrumb a")
        if bc:
            cats = [clean_text(a.get_text()) for a in bc if clean_text(a.get_text()) not in ("Home", "Categories", "All Categories", "")]
            if cats:
                category = cats[-1]

        posts = []
        # Original post
        op_el = soup.select_one(".thread-start .content.full") or soup.select_one(".thread-start .content")
        if op_el:
            # Remove version history table if nested
            for bad in op_el.select(".versions, .versionstable"):
                bad.decompose()
            op_txt = clean_text(op_el.get_text())
            if len(op_txt) >= 25:
                posts.append({
                    "source_site": "cancerchat.cancerresearchuk.org",
                    "source_url": url,
                    "source_type": "scraped_real_forum",
                    "thread_title": title,
                    "forum_category": category,
                    "post_role": "original_post",
                    "text": op_txt,
                })

        # Replies
        for rep in soup.select(".threaded-reply-content.user-defined-markup"):
            rep_txt = clean_text(rep.get_text())
            if len(rep_txt) >= 25:
                role = "nurse_reply" if ("nurse" in category.lower() and ("cancer chat" in rep_txt.lower() or "cancer information" in rep_txt.lower() or "best wishes" in rep_txt.lower())) else "forum_reply"
                posts.append({
                    "source_site": "cancerchat.cancerresearchuk.org",
                    "source_url": url,
                    "source_type": "scraped_real_forum",
                    "thread_title": title,
                    "forum_category": category,
                    "post_role": role,
                    "text": rep_txt,
                })
        return posts
    except Exception:
        return []


def main():
    t0 = time.time()
    story_records = parse_thepatientstory_and_cruk()
    print(f"Parsed {len(story_records)} records from ThePatientStory & CRUK story pages.")

    threads = discover_cancerchat_threads()
    print(f"Discovered {len(threads)} unique Cancer Chat threads. Fetching posts...")

    # Filter threads to ensure strong cervical relevance (title or url contains cervical/smear/colposcopy/lletz/hpv/cin/hysterectomy/brachytherapy)
    cervical_kw = ("cerv", "smear", "colposcop", "lletz", "hpv", "cin", "brachy", "trachelect", "hysterect", "adenocarcinoma", "squamous")
    relevant_threads = [
        t for t in threads
        if any(k in t["url"].lower() or k in t["title"].lower() for k in cervical_kw)
    ]
    print(f"Filtered to {len(relevant_threads)} cervical-specific threads (out of {len(threads)}).")

    forum_records = []
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_and_parse_thread, t): t for t in relevant_threads}
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            forum_records.extend(res)
            if done % 50 == 0 or done == len(relevant_threads):
                print(f"  Fetched {done}/{len(relevant_threads)} threads -> {len(forum_records)} forum posts")

    all_records = story_records + forum_records
    # Deduplicate by exact text
    seen_txt = set()
    deduped = []
    for rec in all_records:
        key = rec["text"].lower()
        if key not in seen_txt:
            seen_txt.add(key)
            deduped.append(rec)

    out_csv = os.path.join(DATA_DIR, "scraped_real_raw.csv")
    fieldnames = ["source_site", "source_url", "source_type", "thread_title", "forum_category", "post_role", "text"]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(deduped)

    summary = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "story_records": len(story_records),
        "discovered_threads": len(threads),
        "cervical_relevant_threads": len(relevant_threads),
        "forum_records_raw": len(forum_records),
        "total_deduped_real_records": len(deduped),
        "output_csv": out_csv,
    }
    with open(os.path.join(DATA_DIR, "scraped_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("DONE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
