# [PENANDA FUNGSI: STUDIO_WEB_TOOLS]
"""Lightweight, read-only web search, webpage fetch, and safe HTTP GET tools
for Local Web Studio's StudioCoderAgent.
"""
from __future__ import annotations

import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any, Dict, List

DEFAULT_TIMEOUT_SEC = 10
MAX_DEFAULT_CHARS = 2500
MAX_ALLOWED_CHARS = 6000
USER_AGENT = "QwenStudioCoder/1.0 (+local-research)"

WEB_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "web_search",
        "description": "Search the web (DuckDuckGo, no API key) for programming docs, library APIs, error fixes, or current references. Returns compact titles, URLs, and snippets.",
        "parameters": {"query": "string (required)", "max_results": "int (optional, default 5, max 8)"},
    },
    {
        "name": "fetch_webpage",
        "description": "Fetch a webpage URL and extract clean readable text (HTML/scripts/styles stripped). Useful for reading docs.python.org, GitHub READMEs, or reference articles.",
        "parameters": {"url": "string (required, http/https)", "max_chars": "int (optional, default 2500, max 6000)"},
    },
    {
        "name": "http_get",
        "description": "Safe curl-style HTTP GET request for JSON APIs or raw text URLs (e.g. PyPI JSON API, GitHub raw files).",
        "parameters": {"url": "string (required, http/https)", "max_chars": "int (optional, default 2500, max 6000)"},
    },
]

WEB_TOOL_NAMES = {s["name"] for s in WEB_TOOL_SCHEMAS}


class _CleanTextExtractor(HTMLParser):
    """Strip script/style/noscript/svg tags and collect visible text."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "head"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t in {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "pre", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self.parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


# [PENANDA FUNGSI: WEB_URL_SAFETY_GUARD]
def _validate_public_url(url: str) -> str:
    clean = str(url or "").strip()
    parsed = urllib.parse.urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Only valid http:// or https:// URLs are allowed.")
    host = parsed.hostname.strip().lower()
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        raise ValueError("Blocked local/internal host.")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ValueError(f"DNS lookup failed for {host}: {exc}") from exc
    for info in infos:
        ip_str = info[4][0]
        ip = ipaddress.ip_address(ip_str)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError(f"Blocked non-public IP address for {host}.")
    return clean


def _cap_chars(val: Any) -> int:
    try:
        n = int(val or MAX_DEFAULT_CHARS)
    except (TypeError, ValueError):
        n = MAX_DEFAULT_CHARS
    return max(300, min(MAX_ALLOWED_CHARS, n))


# [PENANDA FUNGSI: TOOL_WEB_SEARCH]
def tool_web_search(query: str, max_results: int = 5) -> Dict[str, Any]:
    q = str(query or "").strip()
    if not q:
        return {"ok": False, "error": "query cannot be empty."}
    limit = max(1, min(8, int(max_results or 5)))
    try:
        try:
            from ddgs import DDGS  # type: ignore
        except ImportError:
            from duckduckgo_search import DDGS  # type: ignore
        results: List[Dict[str, str]] = []
        with DDGS() as ddgs:
            for row in ddgs.text(q, max_results=limit):
                results.append(
                    {
                        "title": str(row.get("title") or "").strip()[:140],
                        "url": str(row.get("href") or row.get("url") or "").strip(),
                        "snippet": str(row.get("body") or row.get("snippet") or "").strip()[:320],
                    }
                )
        return {"ok": True, "query": q, "count": len(results), "results": results}
    except Exception as exc:
        return {"ok": False, "error": f"web_search failed: {exc}"}


# [PENANDA FUNGSI: TOOL_FETCH_WEBPAGE]
def tool_fetch_webpage(url: str, max_chars: int = MAX_DEFAULT_CHARS) -> Dict[str, Any]:
    limit = _cap_chars(max_chars)
    try:
        safe_url = _validate_public_url(url)
        req = urllib.request.Request(safe_url, headers={"User-Agent": USER_AGENT}, method="GET")
        with urllib.request.urlopen(req, timeout=DEFAULT_TIMEOUT_SEC) as resp:
            ctype = str(resp.headers.get("Content-Type") or "").lower()
            raw_bytes = resp.read(250_000)
            status = getattr(resp, "status", 200)
        text = raw_bytes.decode("utf-8", errors="replace")
        if "html" in ctype or "<html" in text[:500].lower():
            parser = _CleanTextExtractor()
            parser.feed(text)
            text = parser.get_text()
        truncated = len(text) > limit
        return {
            "ok": True,
            "url": safe_url,
            "status": status,
            "content_type": ctype[:80],
            "truncated": truncated,
            "content": text[:limit],
        }
    except Exception as exc:
        return {"ok": False, "error": f"fetch_webpage failed: {exc}"}


# [PENANDA FUNGSI: TOOL_HTTP_GET]
def tool_http_get(url: str, max_chars: int = MAX_DEFAULT_CHARS) -> Dict[str, Any]:
    limit = _cap_chars(max_chars)
    try:
        safe_url = _validate_public_url(url)
        req = urllib.request.Request(safe_url, headers={"User-Agent": USER_AGENT}, method="GET")
        with urllib.request.urlopen(req, timeout=DEFAULT_TIMEOUT_SEC) as resp:
            ctype = str(resp.headers.get("Content-Type") or "").lower()
            raw_bytes = resp.read(250_000)
            status = getattr(resp, "status", 200)
        text = raw_bytes.decode("utf-8", errors="replace").strip()
        if "json" in ctype:
            try:
                text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
            except Exception:
                pass
        truncated = len(text) > limit
        return {
            "ok": True,
            "url": safe_url,
            "status": status,
            "content_type": ctype[:80],
            "truncated": truncated,
            "content": text[:limit],
        }
    except Exception as exc:
        return {"ok": False, "error": f"http_get failed: {exc}"}


def execute_web_tool(tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    args = arguments if isinstance(arguments, dict) else {}
    if tool_name == "web_search":
        return tool_web_search(
            query=str(args.get("query") or ""),
            max_results=int(args.get("max_results") or 5),
        )
    if tool_name == "fetch_webpage":
        return tool_fetch_webpage(
            url=str(args.get("url") or ""),
            max_chars=_cap_chars(args.get("max_chars")),
        )
    if tool_name == "http_get":
        return tool_http_get(
            url=str(args.get("url") or ""),
            max_chars=_cap_chars(args.get("max_chars")),
        )
    return {"ok": False, "error": f"Unknown web tool: {tool_name}"}
