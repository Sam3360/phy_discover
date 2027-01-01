"""Optional metadata-only literature discovery providers.

Provider results are references and retrieval metadata, not reviewed scientific
claims. Full-text retrieval and claim extraction remain explicit future steps.
"""

from __future__ import annotations

import json
import http.client
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalize_doi(value):
    if not isinstance(value, str):
        return None
    doi = value.strip()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
    ):
        if doi.lower().startswith(prefix):
            doi = doi[len(prefix):]
            break
    if doi.lower().startswith("doi:"):
        doi = doi[4:].strip()
    return doi.lower() if doi else None


def _http_json(url, timeout=12, accept=None):
    headers = {
        "User-Agent": "phy-discover/0.3 (scientific metadata discovery)",
    }
    if accept:
        headers["Accept"] = accept
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read(4_000_000)
    return json.loads(raw.decode("utf-8"))


def _paper(primary_id, title, authors, published, url, abstract, source,
           identifiers=None, review_status="unreviewed"):
    return {
        "primary_id": primary_id,
        "title": " ".join(str(title or "").split()),
        "authors": [str(author) for author in authors if str(author).strip()],
        "published": published,
        "url": url,
        "abstract": " ".join(str(abstract or "").split()),
        "source": source,
        "identifiers": identifiers or {},
        "retrieval_time": _utc_now(),
        "review_status": review_status,
        "scientific_content_reviewed": False,
        "content_status": "metadata_only",
    }


def search_arxiv(query, max_results=5, timeout=12):
    params = urllib.parse.urlencode({
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max(1, min(int(max_results), 50)),
    })
    url = f"https://export.arxiv.org/api/query?{params}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "phy-discover/0.3 (scientific metadata discovery)"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read(2_000_000)
    root = ET.fromstring(payload)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    papers = []
    for item in root.findall("atom:entry", ns):
        paper_url = item.findtext("atom:id", default="", namespaces=ns)
        arxiv_id = paper_url.rstrip("/").rsplit("/", 1)[-1] if paper_url else None
        papers.append(_paper(
            arxiv_id,
            item.findtext("atom:title", default="", namespaces=ns),
            [
                author.findtext("atom:name", default="", namespaces=ns)
                for author in item.findall("atom:author", ns)
            ],
            item.findtext("atom:published", default="", namespaces=ns),
            paper_url,
            item.findtext("atom:summary", default="", namespaces=ns),
            "arXiv API",
            {"arxiv": arxiv_id} if arxiv_id else {},
        ))
    return papers


def search_crossref(query, max_results=5, timeout=12):
    params = urllib.parse.urlencode({
        "query.bibliographic": query,
        "rows": max(1, min(int(max_results), 50)),
    })
    url = f"https://api.crossref.org/works?{params}"
    payload = _http_json(url, timeout=timeout)
    papers = []
    for item in payload.get("message", {}).get("items", []):
        title = (item.get("title") or [""])[0]
        authors = [
            " ".join(part for part in (
                author.get("given"), author.get("family")
            ) if part)
            for author in item.get("author", [])
        ]
        published = item.get("published-print") or item.get("published-online")
        date_parts = published.get("date-parts", [[]])[0] if isinstance(published, dict) else []
        published_text = "-".join(str(part) for part in date_parts) if date_parts else None
        doi = item.get("DOI")
        doi = _normalize_doi(doi)
        papers.append(_paper(
            doi,
            title,
            authors,
            published_text,
            item.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
            item.get("abstract"),
            "Crossref",
            {"doi": doi} if doi else {},
        ))
    return papers


def search_openalex(query, max_results=5, timeout=12):
    params = urllib.parse.urlencode({
        "search": query,
        "per-page": max(1, min(int(max_results), 50)),
    })
    url = f"https://api.openalex.org/works?{params}"
    payload = _http_json(url, timeout=timeout)
    papers = []
    for item in payload.get("results", []):
        ids = item.get("ids") or {}
        doi_url = ids.get("doi") or item.get("doi")
        doi = _normalize_doi(doi_url)
        authors = [
            author.get("author", {}).get("display_name")
            for author in item.get("authorships", [])
            if isinstance(author, dict)
        ]
        inverted = item.get("abstract_inverted_index")
        abstract = None
        if isinstance(inverted, dict):
            positions = {}
            for word, indexes in inverted.items():
                for index in indexes:
                    positions[index] = word
            abstract = " ".join(positions[index] for index in sorted(positions))
        papers.append(_paper(
            item.get("id") or ids.get("pmid") or doi,
            item.get("display_name"),
            authors,
            item.get("publication_date"),
            doi_url or item.get("doi") or item.get("id"),
            abstract,
            "OpenAlex",
            {
                key: value for key, value in {
                    "openalex": item.get("id"),
                    "doi": doi,
                    "pmid": ids.get("pmid"),
                }.items() if value
            },
        ))
    return papers


def search_literature(query, max_results=5, providers=None, timeout=12):
    """Search selected providers and retain per-provider failures."""
    provider_functions = {
        "arxiv": search_arxiv,
        "crossref": search_crossref,
        "openalex": search_openalex,
    }
    selected = list(providers or ("arxiv", "crossref", "openalex"))
    papers = []
    errors = []
    for provider in selected:
        function = provider_functions.get(provider)
        if function is None:
            errors.append({"provider": provider, "error": "provider not registered"})
            continue
        try:
            papers.extend(function(query, max_results=max_results, timeout=timeout))
        except (
            http.client.HTTPException,
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
            ET.ParseError,
            ValueError,
        ) as exc:
            errors.append({
                "provider": provider,
                "error": str(exc),
                "transient": isinstance(exc, (
                    http.client.HTTPException,
                    urllib.error.HTTPError,
                    urllib.error.URLError,
                    TimeoutError,
                    OSError,
                )),
            })

    merged = []
    seen = set()
    for paper in papers:
        identifiers = paper.get("identifiers") or {}
        identity = _normalize_doi(identifiers.get("doi"))
        if not identity:
            identity = identifiers.get("arxiv")
        if not identity:
            identity = (paper.get("title") or "").lower() + "\0" + str(paper.get("published") or "")
        identity = str(identity).lower()
        if identity in seen:
            continue
        seen.add(identity)
        merged.append(paper)
    return {
        "query": query,
        "retrieved_at": _utc_now(),
        "providers": selected,
        "papers": merged,
        "errors": errors,
        "review_note": (
            "Metadata and abstracts are not equivalent to reviewing or analysing full papers."
        ),
    }
