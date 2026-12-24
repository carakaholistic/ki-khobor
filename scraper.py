#!/usr/bin/env python3
"""
Ki Khobor? — Serverless News Scraper v3.2
- Single master portal list: reads feeds.txt as authoritative source (falls back to sources.yaml)
- Strictly allows Kolkata, Howrah, South Bengal & generalized National/International editions;
  blocks other Indian city/state edition URL paths (Delhi, Mumbai, Bengaluru, Chennai, etc.)
- Browser-compatible headers so Indian news WAFs (ABP Group / Cloudflare) do not return 403
- Automatic Google News site-RSS fallback (Kolkata/Howrah/South Bengal first, then generalized
  national version if none available) whenever any newspaper's direct RSS feed returns 0 articles
- Clean reader-proxy fallback (r.jina.ai) for Google News JS redirects & Cloudflare-protected articles
- Strict 36-hour freshness filter & Bangladesh (.bd) exclusion
- Exports active portal list for Filter News Source + polite monthly Kolkata discovery suggestion
"""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import os
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus, urljoin, urlparse

import feedparser
import httpx
import trafilatura
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HTTP_TIMEOUT = 10.0
MAX_BYTES = 2 * 1024 * 1024
MAX_ARTICLE_CHARS = 35_000
MAX_FEED_ARTICLES = 300
MAX_PER_SOURCE = 12
MAX_FALLBACK_PER_SOURCE = 8
MAX_AGE_HOURS = 36
SIMILARITY_THRESHOLD = 0.58

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml, text/html;q=0.9, */*;q=0.8",
    "Accept-Language": "en-IN,en;q=0.9,bn-IN;q=0.8,bn;q=0.7",
}

DEFAULT_BLOCKED_DOMAINS = [
    ".bd",
    "prothomalo.com",
    "bdnews24.com",
    "thedailystar.net",
    "jugantor.com",
    "kalerkantho.com",
    "ittefaq.com.bd",
    "samakal.com",
    "dhakatribune.com",
]

ALLOWED_LOCAL_SLUGS = {
    "kolkata",
    "calcutta",
    "howrah",
    "haora",
    "south-bengal",
    "southbengal",
    "dakshin-banga",
    "west-bengal",
    "westbengal",
    "bengal",
}

EXCLUDED_CITY_OR_REGION_SLUGS = {
    "delhi",
    "new-delhi",
    "delhi-news",
    "delhi-ncr",
    "ncr",
    "noida",
    "noida-news",
    "gurugram",
    "gurugram-news",
    "gurgaon",
    "faridabad",
    "ghaziabad",
    "mumbai",
    "mumbai-news",
    "pune",
    "pune-news",
    "nagpur",
    "thane",
    "navi-mumbai",
    "maharashtra",
    "bengaluru",
    "bengaluru-news",
    "bangalore",
    "bangalore-news",
    "mysuru",
    "mysore",
    "karnataka",
    "chennai",
    "chennai-news",
    "madras",
    "coimbatore",
    "madurai",
    "tamil-nadu",
    "tamilnadu",
    "hyderabad",
    "hyderabad-news",
    "secunderabad",
    "telangana",
    "vijayawada",
    "visakhapatnam",
    "andhra-pradesh",
    "kochi",
    "cochin",
    "thiruvananthapuram",
    "kozhikode",
    "kerala",
    "ahmedabad",
    "surat",
    "vadodara",
    "rajkot",
    "gujarat",
    "jaipur",
    "jaipur-news",
    "jodhpur",
    "udaipur",
    "rajasthan",
    "lucknow",
    "lucknow-news",
    "kanpur",
    "varanasi",
    "agra",
    "prayagraj",
    "allahabad",
    "meerut",
    "uttar-pradesh",
    "patna",
    "patna-news",
    "bihar",
    "bhopal",
    "bhopal-news",
    "indore",
    "indore-news",
    "madhya-pradesh",
    "chandigarh",
    "chandigarh-news",
    "ludhiana",
    "amritsar",
    "punjab",
    "haryana",
    "bhubaneswar",
    "cuttack",
    "odisha",
    "guwahati",
    "assam",
    "ranchi",
    "ranchi-news",
    "jamshedpur",
    "jharkhand",
    "raipur",
    "chhattisgarh",
    "dehradun",
    "dehradun-news",
    "uttarakhand",
    "shimla",
    "himachal-pradesh",
    "srinagar",
    "jammu",
    "jammu-and-kashmir",
    "goa",
    "north-east",
    "northeast",
    "north-bengal",
    "northbengal",
    "uttarbanga",
}

CITY_CONTAINER_SEGMENTS = {"city", "cities", "metro", "metros", "state", "states", "local", "edition"}

DISCOVERY_EXCLUDED_HOSTS = {
    "news.google.com",
    "google.com",
    "youtube.com",
    "youtu.be",
    "facebook.com",
    "instagram.com",
    "x.com",
    "twitter.com",
    "msn.com",
    "yahoo.com",
    "reddit.com",
    "linkedin.com",
    "wikipedia.org",
    "epaper.thestatesman.com",
}


def normalize_domain(url_or_host: str) -> str:
    raw = (url_or_host or "").strip().lower()
    if not raw:
        return ""
    if "site:" in raw:
        m = re.search(r"site:([a-z0-9.-]+)", raw)
        if m:
            raw = m.group(1)
    if "://" in raw:
        host = (urlparse(raw).hostname or "").lower()
    else:
        host = raw.split("/")[0].split(":")[0].lower()
    for prefix in ("www.", "m.", "amp.", "feeds.", "rss.", "epaper."):
        if host.startswith(prefix):
            host = host[len(prefix):]
    return host


def is_blocked(url: str, blocked_domains: list[str]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return True
    return any(host.endswith(dom.lower()) or dom.lower() in host for dom in blocked_domains)


def is_other_city_edition(url: str) -> bool:
    """
    Exclude non-Kolkata/Howrah/South-Bengal city & state edition URL paths
    while preserving Kolkata, Howrah, South Bengal, and generalized National/International articles.
    Checks only directory/section path segments so national headlines mentioning another city are kept.
    """
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host or "news.google.com" in host:
        return False

    segments = [seg.strip().lower() for seg in parsed.path.split("/") if seg.strip()]
    if len(segments) <= 1:
        return False

    # Inspect directory/section segments (exclude the final article slug / filename)
    dir_segments = segments[:-1]

    # Always allow explicit Kolkata / Howrah / South Bengal paths (unless explicitly north-bengal)
    if any(seg in {"north-bengal", "northbengal", "uttarbanga"} for seg in dir_segments):
        return True
    if any(
        seg in ALLOWED_LOCAL_SLUGS or any(loc in seg for loc in ("kolkata", "calcutta", "howrah", "south-bengal"))
        for seg in dir_segments
    ):
        return False

    # Check explicit city/state containers like /city/<name>/, /cities/<name>/, /states/<name>/
    for idx, seg in enumerate(dir_segments):
        if seg in EXCLUDED_CITY_OR_REGION_SLUGS:
            return True
        if seg in CITY_CONTAINER_SEGMENTS and idx + 1 < len(dir_segments):
            next_seg = dir_segments[idx + 1]
            if next_seg not in ALLOWED_LOCAL_SLUGS and not any(
                loc in next_seg for loc in ("kolkata", "calcutta", "howrah", "south-bengal", "west-bengal", "bengal")
            ):
                return True

    return False


def parse_timestamp(entry: dict[str, Any]) -> datetime | None:
    for field in ("published", "updated"):
        raw = entry.get(field)
        if raw:
            try:
                dt = parsedate_to_datetime(raw)
                return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
            except Exception:
                pass
    for struct_field in ("published_parsed", "updated_parsed"):
        st = entry.get(struct_field)
        if st:
            try:
                return datetime(*st[:6], tzinfo=timezone.utc)
            except Exception:
                pass
    return None


def is_within_36_hours(pub_dt: datetime | None, now_utc: datetime) -> bool:
    if pub_dt is None:
        return False
    age = now_utc - pub_dt
    return timedelta(hours=-2) <= age <= timedelta(hours=MAX_AGE_HOURS)


def clean_whitespace(text: str) -> str:
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_html(raw: str) -> str:
    text = html_lib.unescape(raw or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    return clean_whitespace(text)


def load_all_sources() -> tuple[list[str], list[dict[str, str]]]:
    blocked: list[str] = list(DEFAULT_BLOCKED_DOMAINS)
    sources: list[dict[str, str]] = []
    seen_feeds: set[str] = set()

    feeds_txt = Path("feeds.txt")
    if feeds_txt.exists():
        for raw_line in feeds_txt.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 4:
                name, lang, region, url = parts[0], parts[1].lower(), parts[2].lower(), parts[3]
            elif len(parts) == 3:
                name, lang, region, url = parts[0], parts[1].lower(), "custom", parts[2]
            else:
                continue
            if url and url not in seen_feeds and not is_blocked(url, blocked):
                seen_feeds.add(url)
                sources.append(
                    {
                        "name": name,
                        "lang": "bn" if lang.startswith("bn") else "en",
                        "region": region or "kolkata",
                        "feed_url": url,
                    }
                )

    if not sources:
        yaml_path = Path("sources.yaml")
        if yaml_path.exists():
            cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            blocked = cfg.get("blocked_domains", blocked)
            for src in cfg.get("sources", []):
                url = (src.get("feed_url") or "").strip()
                if url and url not in seen_feeds and not is_blocked(url, blocked):
                    seen_feeds.add(url)
                    sources.append(
                        {
                            "name": src.get("name", "News").strip(),
                            "lang": src.get("lang", "en").strip().lower(),
                            "region": src.get("region", "kolkata").strip().lower(),
                            "feed_url": url,
                        }
                    )

    return blocked, sources


def build_portal_registry(sources: list[dict[str, str]]) -> list[dict[str, str]]:
    registry: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for src in sources:
        name = src["name"].strip()
        key = name.lower()
        if not name or key in seen_names:
            continue
        seen_names.add(key)
        registry.append(
            {
                "name": name,
                "domain": normalize_domain(src["feed_url"]),
                "lang": src["lang"],
            }
        )
    return registry


def discover_feed_url(client: httpx.Client, url: str) -> str:
    """If user pasted a regular webpage URL in feeds.txt, auto-discover its RSS link if present."""
    try:
        resp = client.get(url, follow_redirects=True)
        if resp.status_code != 200:
            return url
        ct = (resp.headers.get("content-type") or "").lower()
        if "xml" in ct or "rss" in ct or "atom" in ct or resp.text.lstrip().startswith("<?xml"):
            return url
        m = re.search(
            r'<link[^>]+type=["\']application/(?:rss|atom)\+xml["\'][^>]+href=["\']([^"\']+)["\']',
            resp.text,
            re.IGNORECASE,
        )
        if m:
            return urljoin(url, m.group(1))
    except Exception:
        pass
    return url


def fetch_via_reader_proxy(client: httpx.Client, url: str) -> str:
    """Clean fallback for Google News JS redirects & Cloudflare-protected news articles."""
    try:
        resp = client.get(
            f"https://r.jina.ai/{url}",
            headers={"Accept": "text/plain"},
            timeout=7.0,
            follow_redirects=True,
        )
        if resp.status_code != 200 or not resp.text:
            return ""
        raw = resp.text
        marker = raw.find("Markdown Content:")
        content = raw[marker + 17:] if marker != -1 else raw
        lines: list[str] = []
        seen: set[str] = set()
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if (
                not line
                or line.startswith(("![", "#", "* ", "- ", "Title:", "URL Source:", "Published Time:"))
            ):
                continue
            line = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", line)
            line = strip_html(line)
            low = line.lower()
            if len(line) < 45:
                continue
            if any(
                noise in low
                for noise in (
                    "cookie",
                    "subscribe",
                    "all rights reserved",
                    "sign in",
                    "privacy policy",
                    "advertisement",
                )
            ):
                continue
            if line not in seen:
                seen.add(line)
                lines.append(line)
            if len(lines) >= 18:
                break
        return clean_whitespace("\n\n".join(lines))[:MAX_ARTICLE_CHARS]
    except Exception:
        return ""


def fetch_ad_free_text(client: httpx.Client, url: str) -> str:
    is_gnews = "news.google.com" in url.lower()
    if not is_gnews:
        try:
            with client.stream("GET", url, follow_redirects=True) as resp:
                if resp.status_code == 200:
                    chunks = []
                    total = 0
                    for chunk in resp.iter_bytes():
                        total += len(chunk)
                        if total > MAX_BYTES:
                            chunks = []
                            break
                        chunks.append(chunk)
                    if chunks:
                        html = b"".join(chunks).decode("utf-8", errors="ignore")
                        extracted = trafilatura.extract(
                            html,
                            include_comments=False,
                            include_tables=False,
                            include_images=False,
                            include_links=False,
                            no_fallback=False,
                        )
                        if extracted:
                            cleaned = clean_whitespace(extracted)
                            if 120 <= len(cleaned) <= MAX_ARTICLE_CHARS:
                                return cleaned
        except Exception:
            pass

    return fetch_via_reader_proxy(client, url)


def extract_rss_summary(entry: dict[str, Any], title: str, source_name: str = "") -> str:
    raw = ""
    if entry.get("content") and isinstance(entry["content"], list):
        raw = entry["content"][0].get("value", "") or ""
    if not raw:
        raw = entry.get("summary") or entry.get("description") or ""
    cleaned = strip_html(raw)
    low = cleaned.lower()
    if (
        len(cleaned) < 35
        or low == title.lower()
        or (source_name and low == f"{title} {source_name}".lower())
    ):
        return ""
    return cleaned[:MAX_ARTICLE_CHARS]


def clean_google_news_title(title: str, source_name: str) -> str:
    if " - " in title:
        left, right = title.rsplit(" - ", 1)
        if len(left) > 15 and (
            right.strip().lower() == source_name.lower()
            or source_name.lower() in right.strip().lower()
            or right.strip().lower() in source_name.lower()
        ):
            return left.strip()
    return title


def extractive_gist(text: str, lang: str) -> str:
    if lang == "bn":
        parts = [p.strip() for p in re.split(r"(?<=।)\s+", text) if len(p.strip()) > 20]
    else:
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if len(p.strip()) > 25]
    if not parts:
        return text[:220].rsplit(" ", 1)[0] + ("..." if len(text) > 220 else "")
    return " ".join(parts[:2])[:320].strip()


def generate_ai_gist(headline: str, body: str, lang: str, client: httpx.Client) -> str:
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    lang_label = "Bengali" if lang == "bn" else "English"
    prompt = (
        f"Write a crisp 1-to-2 sentence news gist in {lang_label} summarizing the most "
        f"important facts and relevance of this article. Output ONLY the gist text.\n\n"
        f"Headline: {headline}\n\nArticle:\n{body[:2500]}"
    )

    if gemini_key:
        try:
            r = client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key={gemini_key}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.2, "maxOutputTokens": 140},
                },
                timeout=12.0,
            )
            if r.status_code == 200:
                out = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                if out:
                    return clean_whitespace(out)
        except Exception:
            pass

    if groq_key:
        try:
            r = client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {groq_key}"},
                json={
                    "model": "qwen/qwen3.8-27b",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 140,
                },
                timeout=12.0,
            )
            if r.status_code == 200:
                out = r.json()["choices"][0]["message"]["content"].strip()
                if out:
                    return clean_whitespace(out)
        except Exception:
            pass

    return extractive_gist(body, lang)


def deduplicate_and_select_best(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(articles) <= 1:
        return articles

    corpus = [f"{a['headline']} {a['full_text'][:400]}" for a in articles]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    matrix = vectorizer.fit_transform(corpus)
    sim = cosine_similarity(matrix)

    visited = [False] * len(articles)
    unique_best: list[dict[str, Any]] = []

    for i in range(len(articles)):
        if visited[i]:
            continue
        cluster = [i]
        visited[i] = True
        for j in range(i + 1, len(articles)):
            if not visited[j] and sim[i, j] >= SIMILARITY_THRESHOLD:
                visited[j] = True
                cluster.append(j)
        best_idx = max(cluster, key=lambda idx: len(articles[idx]["full_text"]))
        best = dict(articles[best_idx])
        best["related_sources_count"] = len(cluster)
        unique_best.append(best)

    return unique_best


def discover_kolkata_suggestion(
    client: httpx.Client,
    sources: list[dict[str, str]],
    blocked: list[str],
) -> dict[str, str] | None:
    """
    Polite, read-only public RSS check for newer Bengali or English Kolkata news sources.
    Uses only 2 standard public Google News RSS queries (no scraping or aggressive probing),
    so it never triggers anti-bot blocks or ToS issues.
    """
    existing_domains = {normalize_domain(s["feed_url"]) for s in sources}
    existing_names = {s["name"].strip().lower() for s in sources}

    discovery_feeds = [
        ("en", "https://news.google.com/rss/search?q=Kolkata+news+when:7d&hl=en-IN&gl=IN&ceid=IN:en"),
        ("bn", "https://news.google.com/rss/search?q=%E0%A6%95%E0%A6%B2%E0%A6%95%E0%A6%BE%E0%A6%A4%E0%A6%BE+%E0%A6%96%E0%A6%AC%E0%A6%B0+when:7d&hl=bn&gl=IN&ceid=IN:bn"),
    ]

    counts: Counter[str] = Counter()
    meta: dict[str, dict[str, str]] = {}

    for lang, feed_url in discovery_feeds:
        try:
            resp = client.get(feed_url, follow_redirects=True)
            if resp.status_code != 200:
                continue
            parsed = feedparser.parse(resp.text)
        except Exception:
            continue

        for entry in parsed.entries[:40]:
            src_obj = entry.get("source") or {}
            src_name = clean_whitespace(str(src_obj.get("title") or ""))
            src_href = str(src_obj.get("href") or "").strip()
            if not src_name or not src_href:
                continue
            if is_blocked(src_href, blocked):
                continue
            dom = normalize_domain(src_href)
            if not dom or dom in DISCOVERY_EXCLUDED_HOSTS:
                continue
            if any(dom == ex or dom.endswith(f".{ex}") or ex.endswith(f".{dom}") for ex in existing_domains if ex):
                continue
            if src_name.lower() in existing_names:
                continue
            counts[dom] += 1
            if dom not in meta:
                meta[dom] = {"name": src_name, "url": f"https://{dom}", "lang": lang}

    if not counts:
        return None

    best_dom, _ = counts.most_common(1)[0]
    return meta[best_dom]


def collect_from_feed(
    client: httpx.Client,
    src: dict[str, str],
    feed_url: str,
    blocked: list[str],
    now_utc: datetime,
    seen_urls: set[str],
    max_items: int,
    allow_title_fallback: bool = False,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    try:
        resp = client.get(feed_url, follow_redirects=True)
        if resp.status_code != 200:
            return collected
        parsed = feedparser.parse(resp.text)
    except Exception:
        return collected

    for entry in parsed.entries:
        if len(collected) >= max_items:
            break
        link = (entry.get("link") or "").strip()
        raw_title = clean_whitespace(entry.get("title") or "")
        title = clean_google_news_title(raw_title, src["name"])
        if not link or not title or link in seen_urls or is_blocked(link, blocked) or is_other_city_edition(link):
            continue

        pub_dt = parse_timestamp(entry)
        if not is_within_36_hours(pub_dt, now_utc):
            continue

        body = fetch_ad_free_text(client, link)
        if not body:
            body = extract_rss_summary(entry, title, src["name"])
        if not body and allow_title_fallback:
            body = title
        if not body:
            continue

        seen_urls.add(link)
        collected.append(
            {
                "id": hashlib.sha256(link.encode("utf-8")).hexdigest()[:16],
                "headline": title,
                "source": src["name"],
                "lang": src["lang"],
                "region": src["region"],
                "published_at": pub_dt.isoformat(),
                "full_text": body,
                "canonical_url": link,
            }
        )
    return collected


def write_status_page(out_dir: Path, article_count: int, portal_count: int, generated_at: str) -> None:
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ki Khobor? — Feed Status</title>
<style>
  body {{ margin:0; font-family:system-ui,sans-serif; background:#031F1E; color:#FFF7E0; display:grid; place-items:center; min-height:100vh; }}
  main {{ max-width:540px; padding:32px; border:1.5px solid #D4AF37; background:#073332; border-radius:12px; }}
  h1 {{ margin:0 0 8px; color:#F5C84C; font-size:28px; }}
  p {{ margin:8px 0; color:#C2EAE6; line-height:1.55; }}
  a {{ color:#F5C84C; font-weight:600; }}
</style>
</head>
<body>
  <main>
    <h1>Ki Khobor?</h1>
    <p>Serverless News Feed (Last 36 Hours Only) is live and healthy.</p>
    <p><strong>Fresh articles (&le;36h):</strong> {article_count} &middot; <strong>Active portals:</strong> {portal_count}</p>
    <p><strong>Updated (UTC):</strong> {generated_at}</p>
    <p><a href="./feed.json">Inspect feed.json</a></p>
  </main>
</body>
</html>"""
    (out_dir / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    blocked, sources = load_all_sources()
    portals = build_portal_registry(sources)
    now_utc = datetime.now(timezone.utc)
    raw_articles: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    per_source_counts: Counter[str] = Counter()

    with httpx.Client(timeout=HTTP_TIMEOUT, headers=BROWSER_HEADERS) as client:
        # 1. Try all direct RSS feeds listed in feeds.txt
        for src in sources:
            feed_url = discover_feed_url(client, src["feed_url"])
            found = collect_from_feed(
                client=client,
                src=src,
                feed_url=feed_url,
                blocked=blocked,
                now_utc=now_utc,
                seen_urls=seen_urls,
                max_items=MAX_PER_SOURCE,
            )
            raw_articles.extend(found)
            per_source_counts[src["name"]] += len(found)

        # 2. Automatic Google News site-RSS fallback for ANY newspaper that returned 0 articles:
        #    Step A: Strictly Kolkata / Howrah / South Bengal edition first
        #    Step B: If none found, fall back to generalized national version (still filtering other cities)
        for portal in portals:
            name = portal["name"]
            dom = portal["domain"]
            lang = portal["lang"]
            if per_source_counts[name] > 0 or not dom:
                continue
            lang_qs = "hl=bn&gl=IN&ceid=IN:bn" if lang == "bn" else "hl=en-IN&gl=IN&ceid=IN:en"
            local_query = (
                f'site:{dom} (কলকাতা OR হাওড়া OR দক্ষিণবঙ্গ OR পশ্চিমবঙ্গ) when:2d'
                if lang == "bn"
                else f'site:{dom} (Kolkata OR Howrah OR "South Bengal" OR "West Bengal") when:2d'
            )
            local_url = f"https://news.google.com/rss/search?q={quote_plus(local_query)}&{lang_qs}"
            fallback_src = {
                "name": name,
                "lang": lang,
                "region": "kolkata",
                "feed_url": local_url,
            }
            found = collect_from_feed(
                client=client,
                src=fallback_src,
                feed_url=local_url,
                blocked=blocked,
                now_utc=now_utc,
                seen_urls=seen_urls,
                max_items=MAX_FALLBACK_PER_SOURCE,
                allow_title_fallback=True,
            )
            mode = "Kolkata/Howrah/South Bengal"
            if not found:
                national_url = f"https://news.google.com/rss/search?q={quote_plus(f'site:{dom} when:2d')}&{lang_qs}"
                fallback_src["region"] = "national"
                fallback_src["feed_url"] = national_url
                found = collect_from_feed(
                    client=client,
                    src=fallback_src,
                    feed_url=national_url,
                    blocked=blocked,
                    now_utc=now_utc,
                    seen_urls=seen_urls,
                    max_items=MAX_FALLBACK_PER_SOURCE,
                    allow_title_fallback=True,
                )
                mode = "National"
            raw_articles.extend(found)
            per_source_counts[name] += len(found)
            print(f"[Fallback:{mode}] {name} ({dom}) -> {len(found)} fresh articles")

        deduped = deduplicate_and_select_best(raw_articles)
        deduped.sort(key=lambda a: a["published_at"], reverse=True)
        deduped = deduped[:MAX_FEED_ARTICLES]

        for article in deduped:
            article["gist"] = generate_ai_gist(
                article["headline"], article["full_text"], article["lang"], client
            )

        suggested_source = discover_kolkata_suggestion(client, sources, blocked)

    out_dir = Path("public")
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_at = now_utc.isoformat()
    payload = {
        "app_name": "Ki Khobor?",
        "max_age_hours": MAX_AGE_HOURS,
        "generated_at": generated_at,
        "count": len(deduped),
        "portals": portals,
        "suggested_source": suggested_source,
        "articles": deduped,
    }
    (out_dir / "feed.json").write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    write_status_page(out_dir, len(deduped), len(portals), generated_at)
    summary = ", ".join(f"{p['name']}={per_source_counts[p['name']]}" for p in portals)
    print(f"Published {len(deduped)} fresh (<=36h) articles from {len(portals)} portals: {summary}")


if __name__ == "__main__":
    main()
