"""Polite sitemap-driven crawler for Urdu news sites (our own >= 50 MB).

Rules enforced in code (from the assignment's collection rules):

* ``robots.txt`` is fetched for every site and every URL is checked with
  :class:`urllib.robotparser.RobotFileParser` before it is requested.
* The delay between requests to a site is ``max(crawl-delay, --min-delay)``.
* Only public article pages listed in the site's own sitemaps are fetched:
  nothing behind a login or paywall, no comment sections, no social media,
  no user profiles (no personal data).
* Sites whose terms forbid crawling or dataset creation (e.g. BBC Urdu,
  Rekhta) are not in :data:`SITES`.

Evidence of collection is kept under ``data/raw/scrape/<site>/``:

* ``crawl_log.jsonl``  one line per request: URL, UTC time, HTTP status,
  bytes of HTML, bytes of extracted text, robots decision;
* ``pages-*.jsonl.gz`` the raw HTML plus the extracted title/date/text.

The crawl is resumable (already-logged URLs are skipped) and visits the
newest articles first, because FineWeb-2 only covers crawls up to April 2024.

Usage::

    python -m collection.scrape_news crawl --sites voa express ary dailypakistan
    python -m collection.scrape_news export      # -> data/interim/scraped_news/
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import sys
import threading
import time
import urllib.robotparser
import zlib
from urllib.parse import urlparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from defusedxml import ElementTree as ET  # sitemaps are untrusted XML

import requests
import trafilatura

from collection.common import ShardWriter

USER_AGENT = "Mozilla/5.0 (compatible; CS417-UrduCorpusBot/1.0; NUST student coursework, non-commercial)"
RAW_DIR = Path("data/raw/scrape")
#: Hard caps so a hostile or broken server cannot exhaust memory.
MAX_RESPONSE_BYTES = 20 << 20      # one HTTP response body
MAX_SITEMAP_BYTES = 100 << 20      # one decompressed sitemap


@dataclass(frozen=True)
class Site:
    name: str
    base: str
    sitemap: str
    #: Only URLs matching this regex are treated as articles.
    article_re: str
    #: Only child sitemaps matching this regex are expanded.
    child_re: str = r".*"
    licence: str = "Copyright of the publisher; crawled per robots.txt for coursework, not redistributed."
    #: Drop articles whose text credits a wire agency (VOA: only VOA-produced text is public domain).
    drop_wire: bool = False
    target_mb: float = 25.0
    max_child_sitemaps: int = 400
    #: Which end of the numbered child sitemaps is newest: "desc" when the
    #: highest number / latest lastmod is newest, "asc" when sitemap 1 is.
    child_order: str = "desc"


SITES: dict[str, Site] = {
    s.name: s
    for s in [
        Site("voa", "https://www.urduvoa.com", "https://www.urduvoa.com/sitemap.xml",
             article_re=r"^https://www\.urduvoa\.com/a/", child_re=r"sitemap_\d+_\d+\.xml",
             licence="Public domain (text produced by Voice of America); wire-agency items dropped.",
             drop_wire=True, target_mb=40, child_order="asc"),
        Site("express", "https://www.express.pk", "https://www.express.pk/sitemap.xml",
             article_re=r"^https://www\.express\.pk/story/", child_re=r"posts-\d+\.xml|latest",
             target_mb=25, child_order="asc"),
        Site("ary", "https://urdu.arynews.tv", "https://urdu.arynews.tv/sitemap.xml",
             article_re=r"^https://urdu\.arynews\.tv/[^/]+/?$", child_re=r"post-sitemap\d*\.xml",
             target_mb=20),
        Site("dailypakistan", "https://dailypakistan.com.pk", "https://dailypakistan.com.pk/sitemap.xml",
             article_re=r"^https://dailypakistan\.com\.pk/\d{2}-[A-Za-z]{3}-\d{4}/\d+",
             child_re=r"sitemap_\d{4}-\d{2}-\d{2}\.xml", target_mb=20),
        Site("nawaiwaqt", "https://www.nawaiwaqt.com.pk", "https://www.nawaiwaqt.com.pk/sitemap.xml",
             article_re=r"^https://www\.nawaiwaqt\.com\.pk/\d{2}-[A-Za-z]{3}-\d{4}/\d+",
             child_re=r"sitemap_\d{4}-\d{2}-\d{2}\.xml", target_mb=20),
        # Blogs / opinion (robots.txt asks for a 20 s crawl delay, which we honour).
        Site("humsub", "https://www.humsub.com.pk", "https://www.humsub.com.pk/sitemap_index.xml",
             article_re=r"^https://www\.humsub\.com\.pk/\d+/[^/]+/?$", child_re=r"post-sitemap\d*\.xml",
             target_mb=10),
    ]
}

_WIRE_CREDIT = re.compile(r"اے پی|رائٹرز|اے ایف پی|\bAP\b|\bAFP\b|Reuters")


def extract(html: str, url: str = "") -> dict:
    """Main-text extraction with trafilatura: precision mode first (less
    boilerplate), falling back to the default mode, which some layouts
    (e.g. express.pk) need."""
    for precision in (True, False):
        out = trafilatura.extract(html, url=url, output_format="json", with_metadata=True,
                                  include_comments=False, include_tables=False,
                                  favor_precision=precision)
        rec = json.loads(out) if out else {}
        if len(rec.get("text") or "") >= 200:
            return rec
    return rec


@dataclass
class _Politeness:
    delay: float
    last: float = field(default=0.0)

    def wait(self) -> None:
        now = time.monotonic()
        if now - self.last < self.delay:
            time.sleep(self.delay - (now - self.last))
        self.last = time.monotonic()


class SiteCrawler:
    """Crawl one site; safe to run alongside crawlers for other sites."""

    def __init__(self, site: Site, min_delay: float, log: callable = print):
        self.site = site
        self.dir = RAW_DIR / site.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.log = log

        self.robots = urllib.robotparser.RobotFileParser()
        robots_url = site.base + "/robots.txt"
        resp = self.session.get(robots_url, timeout=30)
        (self.dir / "robots.txt").write_text(resp.text, encoding="utf-8")
        self.robots.parse(resp.text.splitlines())
        delay = self.robots.crawl_delay(USER_AGENT) or self.robots.crawl_delay("*") or 0
        self.polite = _Politeness(max(float(delay), min_delay))

        self.seen: set[str] = set()
        self.text_bytes = 0
        log_path = self.dir / "crawl_log.jsonl"
        if log_path.exists():
            for line in log_path.open(encoding="utf-8"):
                rec = json.loads(line)
                self.seen.add(rec["url"])
                self.text_bytes += rec.get("text_bytes", 0)
        self._log_fh = log_path.open("a", encoding="utf-8")
        n_existing = len(list(self.dir.glob("pages-*.jsonl.gz")))
        self._pages = gzip.open(self.dir / f"pages-{n_existing:04d}.jsonl.gz", "at", encoding="utf-8")

    # ---------------------------------------------------------------- #
    def _same_site(self, url: str) -> bool:
        """Only follow URLs on the site's own host (sitemaps can list any URL)."""
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        base = (urlparse(self.site.base).hostname or "").lower()
        root = base.removeprefix("www.")
        return parsed.scheme in ("http", "https") and (host == base or host == root or host.endswith("." + root))

    def _get(self, url: str, max_redirects: int = 5) -> requests.Response | None:
        """Fetch ``url`` politely. Redirects are followed by hand so that every
        hop is re-checked against the same-site rule and robots.txt."""
        for _ in range(max_redirects + 1):
            if not self._same_site(url):
                self._record(url, status=None, robots="skipped", error="off_site")
                return None
            if not self.robots.can_fetch(USER_AGENT, url):
                self._record(url, status=None, robots="disallowed")
                return None
            self.polite.wait()
            try:
                resp = self.session.get(url, timeout=30, stream=True, allow_redirects=False)
                if resp.is_redirect and resp.headers.get("location"):
                    url = requests.compat.urljoin(url, resp.headers["location"])
                    resp.close()
                    continue
                body = resp.raw.read(MAX_RESPONSE_BYTES + 1, decode_content=True)
                resp.close()
            except (requests.RequestException, OSError) as exc:
                self._record(url, status=None, robots="allowed", error=type(exc).__name__)
                return None
            if len(body) > MAX_RESPONSE_BYTES:
                self._record(url, status=resp.status_code, robots="allowed", error="too_large")
                return None
            resp._content = body  # make .content / .text work on the capped body
            return resp
        self._record(url, status=None, robots="allowed", error="too_many_redirects")
        return None

    def _record(self, url: str, status: int | None, robots: str, **extra) -> None:
        rec = {"url": url, "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "status": status, "robots": robots, **extra}
        self._log_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._log_fh.flush()
        self.seen.add(url)

    # ---------------------------------------------------------------- #
    def _sitemap_entries(self, url: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        """Return (child sitemaps, page URLs), each as (loc, lastmod)."""
        resp = self._get(url)
        if resp is None or resp.status_code != 200:
            return [], []
        data = resp.content
        if url.endswith(".gz") or data[:2] == bytes([0x1F, 0x8B]):
            try:  # bounded decompression: refuse gzip bombs
                d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                out = d.decompress(data, MAX_SITEMAP_BYTES)
                if d.unconsumed_tail:
                    return [], []
                data = out
            except zlib.error:
                pass
        try:
            root = ET.parse(io.BytesIO(data)).getroot()
        except ET.ParseError:
            return [], []
        children, pages = [], []
        for el in root:
            tag = el.tag.rsplit("}", 1)[-1]
            loc = next((c.text.strip() for c in el if c.tag.endswith("loc") and c.text), None)
            lastmod = next((c.text.strip() for c in el if c.tag.endswith("lastmod") and c.text), "")
            if not loc:
                continue
            (children if tag == "sitemap" else pages).append((loc, lastmod))
        return children, pages

    def discover(self):
        """Yield article URLs, newest child sitemaps first."""
        children, pages = self._sitemap_entries(self.site.sitemap)
        child_re = re.compile(self.site.child_re)
        children = [c for c in children if child_re.search(c[0])]
        # Newest first, judged by the numbers in the sitemap name (sequence
        # numbers or dates); see Site.child_order for the direction.
        def key(item):
            return [int(x) for x in re.findall(r"\d+", item[0])]
        children.sort(key=key, reverse=self.site.child_order == "desc")
        art_re = re.compile(self.site.article_re)
        queue = [p for p in pages if art_re.search(p[0])]
        for child, _ in children[: self.site.max_child_sitemaps]:
            yield from (p for p, _ in sorted(queue, key=lambda x: x[1], reverse=True))
            queue = []
            sub_children, sub_pages = self._sitemap_entries(child)
            queue = [p for p in sub_pages if art_re.search(p[0])]
            # Nested indexes (rare): expand one more level.
            for sc, _ in sub_children:
                queue += [p for p in self._sitemap_entries(sc)[1] if art_re.search(p[0])]
        yield from (p for p, _ in sorted(queue, key=lambda x: x[1], reverse=True))

    # ---------------------------------------------------------------- #
    def crawl(self) -> None:
        target = self.site.target_mb * 2**20
        self.log(f"[{self.site.name}] start: {self.text_bytes / 2**20:.1f} MB already, "
                 f"target {self.site.target_mb} MB, delay {self.polite.delay:.1f}s")
        for url in self.discover():
            if self.text_bytes >= target:
                break
            if url in self.seen:
                continue
            resp = self._get(url)
            if resp is None:
                continue
            html = resp.text if resp.status_code == 200 else ""
            rec = extract(html, url) if html else {}
            text = rec.get("text") or ""
            if self.site.drop_wire and _WIRE_CREDIT.search(text[:300] + text[-300:]):
                self._record(url, resp.status_code, "allowed", html_bytes=len(html), text_bytes=0, dropped="wire_credit")
                continue
            tb = len(text.encode("utf-8"))
            self._pages.write(json.dumps({
                "url": url, "site": self.site.name, "status": resp.status_code,
                "title": rec.get("title") or "", "date": rec.get("date") or "",
                "text": text, "html": html,
            }, ensure_ascii=False) + "\n")
            self._record(url, resp.status_code, "allowed", html_bytes=len(html), text_bytes=tb)
            self.text_bytes += tb
            if len(self.seen) % 200 == 0:
                self._pages.flush()
                self.log(f"[{self.site.name}] {len(self.seen):,} urls, {self.text_bytes / 2**20:.1f} MB text")
        self._pages.close()
        self._log_fh.close()
        self.log(f"[{self.site.name}] done: {self.text_bytes / 2**20:.1f} MB text")


def crawl(site_names: list[str], min_delay: float) -> None:
    lock = threading.Lock()

    def log(msg: str) -> None:
        with lock:
            print(time.strftime("%H:%M:%S"), msg, flush=True)

    def run(name: str) -> None:
        try:
            SiteCrawler(SITES[name], min_delay, log).crawl()
        except Exception as exc:  # one site failing must not stop the others
            log(f"[{name}] FAILED: {exc!r}")

    threads = [threading.Thread(target=run, args=(n,), daemon=True) for n in site_names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def _read_lines_tolerant(path: Path):
    """Yield lines of a gzip file, stopping quietly at a truncated end
    (a crawl that was interrupted mid-write)."""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            yield from fh
    except (EOFError, OSError):
        return


def export(out_dir: Path, min_chars: int = 200) -> None:
    """Convert crawled pages of every site into interim shards."""
    n = 0
    with ShardWriter(out_dir) as w:
        for site_dir in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
            seen_text: set[int] = set()
            for path in sorted(site_dir.glob("pages-*.jsonl.gz")):
                for line in _read_lines_tolerant(path):
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:  # truncated last line of an interrupted crawl
                        continue
                    text = rec.get("text") or ""
                    if len(text) < min_chars and rec.get("html"):
                        # Pages crawled before an extractor fix: re-extract from the saved HTML.
                        re_rec = extract(rec["html"], rec["url"])
                        text = re_rec.get("text") or ""
                        rec["title"] = rec.get("title") or re_rec.get("title", "")
                    if len(text) < min_chars or hash(text) in seen_text:
                        continue
                    seen_text.add(hash(text))
                    n += 1
                    w.write({"id": f"{rec['site']}-{n}", "source": "scraped_news", "url": rec["url"],
                             "title": rec.get("title", ""), "text": text,
                             "meta": {"site": rec["site"], "date": rec.get("date", "")}})
    print(f"scraped_news: {w.docs:,} docs, {w.text_bytes / 2**20:,.1f} MiB")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crawl")
    c.add_argument("--sites", nargs="+", default=list(SITES))
    c.add_argument("--min-delay", type=float, default=1.0, help="seconds between requests to one site")
    e = sub.add_parser("export")
    e.add_argument("--out", type=Path, default=Path("data/interim/scraped_news"))
    args = ap.parse_args()
    if args.cmd == "crawl":
        crawl(args.sites, args.min_delay)
    else:
        export(args.out)


if __name__ == "__main__":
    main()
