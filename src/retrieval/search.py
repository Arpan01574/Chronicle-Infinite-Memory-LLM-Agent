"""Optional text search through a single fixed endpoint. Never fetch result URLs."""

from html.parser import HTMLParser
from urllib.parse import parse_qs, urlsplit

import httpx

ENDPOINT = "https://html.duckduckgo.com/html/"
PROVIDER = "DuckDuckGo (html.duckduckgo.com)"


class SearchUnavailable(ValueError):
    """The single approved search did not return a usable result page."""


class VerificationRequired(SearchUnavailable):
    """The provider requires an interactive check. Never replay the query."""


class Results(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.field = None
        self.current = None
        self.empty = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if "no-results" in classes or "result--no-result" in classes:
            self.empty = True
        if tag != "a":
            return
        self.field = None
        if "result__a" in classes:
            self.current = None
            if len(self.rows) >= 3:
                return
            url = attrs.get("href") or ""
            parsed = urlsplit(url)
            if parsed.hostname in {
                "duckduckgo.com",
                "www.duckduckgo.com",
                "html.duckduckgo.com",
            }:
                url = parse_qs(parsed.query).get("uddg", [""])[0]
            dest = urlsplit(url)
            if (
                dest.scheme != "https"
                or not dest.hostname
                or dest.username is not None
                or invalid_link(url)
            ):
                return
            self.rows.append(dict(title="", href=url, body=""))
            self.current = self.rows[-1]
            self.field = "title"
        elif "result__snippet" in classes and self.current and not self.current["body"]:
            self.field = "body"

    def handle_endtag(self, tag):
        if tag == "a":
            self.field = None

    def handle_data(self, data):
        if self.field:
            row = self.rows[-1]
            row[self.field] = (row[self.field] + data)[:600]


def invalid_link(url):
    return len(url) > 1500 or any(c in '<>"' or c.isspace() or ord(c) < 32 for c in url)


def search(query, *, transport=None):
    from src.agent import control

    control.check()
    if not query.strip() or len(query) > 500:
        raise ValueError("Invalid search query")
    with httpx.Client(
        timeout=control.remaining(8),
        follow_redirects=False,
        trust_env=False,
        transport=transport,
    ) as client:
        with client.stream("POST", ENDPOINT, data={"q": query}) as response:
            mime = response.headers.get("content-type", "").partition(";")[0].strip()
            if response.status_code not in {200, 202} or mime.lower() != "text/html":
                raise SearchUnavailable("Search provider unavailable")
            body = bytearray()
            for part in response.iter_bytes():
                control.check()
                body.extend(part)
                if len(body) > 1_000_000:
                    raise SearchUnavailable("Search provider response too large")
    if b"challenge-form" in body or b"anomaly-modal" in body:
        raise VerificationRequired("Search provider requires verification")
    if response.status_code != 200:
        raise SearchUnavailable("Search provider unavailable")
    results = Results()
    try:
        results.feed(body.decode("utf8"))
        results.close()
    except ValueError:
        raise SearchUnavailable("Invalid search response") from None
    if not results.rows and not results.empty:
        raise SearchUnavailable("Unrecognized search response")
    return results.rows
