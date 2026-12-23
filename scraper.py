#!/usr/bin/env python3
"""
Ki Khobor? — Serverless News Scraper v3
- Single master portal list: reads feeds.txt as authoritative source (falls back to sources.yaml)
- Strict 36-hour freshness filter & Bangladesh (.bd) exclusion
- Strips ads via Trafilatura (with clean RSS summary fallback for paywalled articles like Mint)
- Deduplicates clusters, generates crisp gists, and exports active portal list for Source Filter
- Includes compliant, polite Kolkata online newspaper discovery (read-only public RSS check)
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
from urllib.parse import urljoin, urlparse

import feedparser
import httpx
import trafilatura
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HTTP_TIMEOUT = 8.0
MAX_BYTES = 2 * 1024 * 1024
MAX_ARTICLE_CHARS = 35_000
MAX_FEED_ARTICLES = 240
MAX_PER_SOURCE = 12
MAX_AGE_HOURS = 36
SIMILARITY_THRESHOLD = 0.58

USER_AGENT = (
    "Mozilla/5.0 (compatible; KiKhoborPersonalReader/3.0; "
    "+https://github.com/carakaholistic/ki-khobor)"
)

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

    # Fallback to sources.yaml only if feeds.txt is missing or empty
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


def fetch_ad_free_text(client: httpx.Client, url: str) -> str:
    try:
        with client.stream("GET", url, follow_redirects=True) as resp:
            if resp.status_code != 200:
                return ""
            chunks = []
            total = 0
            for chunk in resp.iter_bytes():
                total += len(chunk)
                if total > MAX_BYTES:
                    return ""
                chunks.append(chunk)
            html = b"".join(chunks).decode("utf-8", errors="ignore")
    except Exception:
        return ""

    extracted = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=False,
        include_images=False,
        include_links=False,
        no_fallback=False,
    )
    if not extracted:
        return ""
    cleaned = clean_whitespace(extracted)
    if len(cleaned) < 120 or len(cleaned) > MAX_ARTICLE_CHARS:
        return ""
    return cleaned


def extract_rss_summary(entry: dict[str, Any], title: str) -> str:
    raw = ""
    if entry.get("content") and isinstance(entry["content"], list):
        raw = entry["content"][0].get("value", "") or ""
    if not raw:
        raw = entry.get("summary") or entry.get("description") or ""
    cleaned = strip_html(raw)
    if len(cleaned) < 40 or cleaned.lower() == title.lower():
        return ""
    return cleaned[:MAX_ARTICLE_CHARS]


def extractive_gist(text: str, lang: str) -> str:
    if lang == "bn":
        parts = [p.strip() for p in re.split(r"(?<=।)\s+", text) if len(p.strip()) > 20]
    else:
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if len(p.strip()) > 25]
    if not parts:
        return text[:220].rsplit(" ", 1)[0] + "..."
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

    with httpx.Client(timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT}) as client:
        for src in sources:
            feed_url = discover_feed_url(client, src["feed_url"])
            try:
                resp = client.get(feed_url, follow_redirects=True)
                if resp.status_code != 200:
                    continue
                parsed = feedparser.parse(resp.text)
            except Exception:
                continue

            count = 0
            for entry in parsed.entries:
                if count >= MAX_PER_SOURCE:
                    break
                link = (entry.get("link") or "").strip()
                title = clean_whitespace(entry.get("title") or "")
                if not link or not title or link in seen_urls or is_blocked(link, blocked):
                    continue

                pub_dt = parse_timestamp(entry)
                if not is_within_36_hours(pub_dt, now_utc):
                    continue

                body = fetch_ad_free_text(client, link)
                if not body:
                    body = extract_rss_summary(entry, title)
                if not body:
                    continue

                seen_urls.add(link)
                raw_articles.append(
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
                count += 1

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
    print(f"Published {len(deduped)} fresh (<=36h) articles from {len(portals)} portals to public/feed.json")


if __name__ == "__main__":
    main()
