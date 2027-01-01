"""Literature discovery, retrieval status, and conservative claim extraction.

Provider results may contain metadata, abstracts, or retrieved open arXiv source.
No retrieval level is promoted to a full scientific review without explicit extraction
and provenance.
"""

from __future__ import annotations

import json
import hashlib
import http.client
import io
import re
import tarfile
import zipfile
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
import html
from pathlib import Path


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
    cleaned_abstract = " ".join(str(abstract or "").split())
    cleaned_abstract = re.sub(r"<[^>]+>", " ", html.unescape(cleaned_abstract))
    cleaned_abstract = " ".join(cleaned_abstract.split())
    return {
        "primary_id": primary_id,
        "title": " ".join(str(title or "").split()),
        "authors": [str(author) for author in authors if str(author).strip()],
        "published": published,
        "url": url,
        "abstract": cleaned_abstract,
        "source": source,
        "identifiers": identifiers or {},
        "retrieval_time": _utc_now(),
        "review_status": review_status,
        "scientific_content_reviewed": False,
        "content_status": "abstract_only" if cleaned_abstract else "metadata_only",
        "claimed_text": [],
        "retrieval": {
            "abstract_retrieved": bool(cleaned_abstract),
            "full_text_retrieved": False,
            "full_text_extracted": False,
        },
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


def search_literature(query, max_results=5, providers=None, timeout=12, cache_dir=None):
    """Search selected providers and retain per-provider failures."""
    selected = list(providers or ("arxiv", "crossref", "openalex"))
    cache_path = None
    if cache_dir:
        cache_key = hashlib.sha256(
            json.dumps(
                {"query": query, "max_results": max_results, "providers": selected},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        cache_path = Path(cache_dir).expanduser() / "literature" / f"{cache_key}.json"
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and isinstance(cached.get("papers"), list):
                    cached["cache_status"] = "cache_hit"
                    cached["cache_path"] = str(cache_path)
                    return cached
            except (OSError, json.JSONDecodeError):
                pass

    provider_functions = {
        "arxiv": search_arxiv,
        "crossref": search_crossref,
        "openalex": search_openalex,
    }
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
    merged = analyze_literature(merged)
    result = {
        "query": query,
        "retrieved_at": _utc_now(),
        "providers": selected,
        "papers": merged,
        "errors": errors,
        "review_note": (
            "Metadata and abstracts are not equivalent to reviewing or analysing full papers."
        ),
    }
    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False),
                encoding="utf-8",
            )
        except OSError:
            pass
    return result


def extract_abstract_claims(paper):
    """Extract only verbatim abstract sentences with a transparent evidence label."""
    abstract = paper.get("abstract") if isinstance(paper, dict) else ""
    if not isinstance(abstract, str) or not abstract.strip():
        return []
    claims = []
    for sentence in re.split(r"(?<=[.!?])\s+", abstract.strip()):
        sentence = " ".join(sentence.split())
        if not sentence:
            continue
        lowered = sentence.lower()
        claim_type = "abstract_statement"
        if re.search(r"\b(conclude|found|observed|measured|demonstrate|show(s|ed)?|report)\b", lowered):
            claim_type = "finding"
        elif re.search(r"\b(limit|limited|uncertain|unknown|caveat|assumption)\b", lowered):
            claim_type = "limitation"
        elif re.search(r"\b(method|using|dataset|experiment|measurement)\b", lowered):
            claim_type = "method_or_data"
        claims.append({
            "text": sentence,
            "claim_type": claim_type,
            "source_level": "abstract",
            "provenance": {
                "paper_primary_id": paper.get("primary_id"),
                "title": paper.get("title"),
                "doi": (paper.get("identifiers") or {}).get("doi"),
                "url": paper.get("url"),
                "retrieval_time": paper.get("retrieval_time"),
                "source": paper.get("source"),
            },
        })
    return claims


def paper_duplicate_key(paper):
    if not isinstance(paper, dict):
        return None
    identifiers = paper.get("identifiers") or {}
    doi = _normalize_doi(identifiers.get("doi"))
    if doi:
        return f"doi:{doi}"
    arxiv = identifiers.get("arxiv")
    if arxiv:
        arxiv = str(arxiv).split("v")[0].lower()
        return f"arxiv:{arxiv}"
    title = re.sub(r"[^a-z0-9]+", " ", str(paper.get("title") or "").lower()).strip()
    published = str(paper.get("published") or "")
    if title:
        return f"title-date:{title}|{published[:10]}"
    return None


def deduplicate_papers(papers):
    merged = []
    keys = {}
    for paper in papers:
        if not isinstance(paper, dict):
            continue
        key = paper_duplicate_key(paper)
        if key is None:
            merged.append(paper)
            continue
        if key in keys:
            existing = keys[key]
            existing_sources = existing.setdefault("sources", [])
            if paper.get("source") not in existing_sources:
                existing_sources.append(paper.get("source"))
            if paper.get("abstract") and not existing.get("abstract"):
                existing["abstract"] = paper["abstract"]
                existing.setdefault("retrieval", {})["abstract_retrieved"] = True
                existing["content_status"] = "abstract_only"
            continue
        paper = dict(paper)
        paper["sources"] = [paper.get("source")] if paper.get("source") else []
        keys[key] = paper
        merged.append(paper)
    return merged


def analyze_literature(papers):
    """Attach verbatim abstract claims and explicitly preserve retrieval scope."""
    analyzed = []
    for paper in deduplicate_papers(papers):
        item = dict(paper)
        item["abstract_claims"] = extract_abstract_claims(item)
        item["claimed_text"] = item["abstract_claims"]
        if item.get("abstract"):
            item["content_status"] = "abstract_only"
        elif item.get("retrieval", {}).get("full_text_extracted"):
            item["content_status"] = "full_text_extracted"
        else:
            item["content_status"] = "metadata_only"
        analyzed.append(item)
    return analyzed


def retrieve_arxiv_source(arxiv_id, timeout=20, max_bytes=8_000_000):
    """Retrieve an arXiv source archive and extract text without external dependencies."""
    arxiv_id = str(arxiv_id or "").strip()
    arxiv_id = re.sub(r"^https?://arxiv\.org/(?:abs|pdf)/", "", arxiv_id)
    arxiv_id = arxiv_id.split(".pdf")[0].rstrip("/")
    if not arxiv_id:
        raise ValueError("An arXiv identifier is required")

    url = f"https://export.arxiv.org/e-print/{urllib.parse.quote(arxiv_id)}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "phy-discover/0.4 (open scientific literature retrieval)"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("arXiv source archive exceeds the retrieval limit")

    extracted = []
    if raw.startswith(b"\x1f\x8b"):
        try:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
                for member in archive.getmembers():
                    if not member.isfile() or not member.name.lower().endswith((".tex", ".txt", ".md")):
                        continue
                    handle = archive.extractfile(member)
                    if handle is None:
                        continue
                    text = handle.read(max_bytes).decode("utf-8", errors="replace")
                    extracted.append({"path": member.name, "text": text})
        except tarfile.TarError:
            pass
    elif raw.startswith(b"PK"):
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            for member in archive.infolist():
                if member.is_dir() or not member.filename.lower().endswith((".tex", ".txt", ".md")):
                    continue
                text = archive.read(member, pwd=None).decode("utf-8", errors="replace")
                extracted.append({"path": member.filename, "text": text})

    if not extracted:
        raise ValueError("The arXiv source archive contained no readable .tex/.txt/.md files")

    combined = "\n\n".join(item["text"] for item in extracted)
    equations = []
    for pattern in (
        r"\$(.+?)\$",
        r"\\begin\{equation\*?\}(.*?)\\end\{equation\*?\}",
        r"\\begin\{align\*?\}(.*?)\\end\{align\*?\}",
    ):
        for match in re.findall(pattern, combined, flags=re.DOTALL):
            equation = " ".join(match.split())
            if equation and equation not in equations:
                equations.append(equation)

    source_hash = hashlib.sha256(raw).hexdigest()
    return {
        "arxiv_id": arxiv_id,
        "retrieved_at": _utc_now(),
        "source_url": url,
        "content_sha256": source_hash,
        "files": [
            {"path": item["path"], "sha256": hashlib.sha256(item["text"].encode("utf-8")).hexdigest()}
            for item in extracted
        ],
        "text": combined[:max_bytes],
        "equations": equations[:100],
        "extraction_status": "source_tex_extracted",
        "scientific_content_reviewed": False,
    }


def inspect_paper(paper, timeout=20, retrieve_arxiv_source=False):
    """Inspect a paper with retrieval scope and optionally retrieve open arXiv source."""
    item = dict(paper)
    item.setdefault("retrieval", {
        "abstract_retrieved": False,
        "full_text_retrieved": False,
        "full_text_extracted": False,
    })
    item["abstract_claims"] = extract_abstract_claims(item)
    item["claimed_text"] = item["abstract_claims"]
    item["retrieval"]["abstract_retrieved"] = bool(item.get("abstract"))
    item["scientific_content_reviewed"] = False

    arxiv_id = (item.get("identifiers") or {}).get("arxiv")
    if arxiv_id and retrieve_arxiv_source:
        try:
            source = retrieve_arxiv_source(arxiv_id, timeout=timeout)
            item["arxiv_source"] = source
            item["retrieval"]["full_text_retrieved"] = True
            item["retrieval"]["full_text_extracted"] = True
            item["scientific_content_reviewed"] = False
            item["content_status"] = "full_text_extracted"
            item["full_text_equations"] = source["equations"]
        except (http.client.HTTPException, urllib.error.HTTPError, urllib.error.URLError,
                TimeoutError, OSError, ValueError) as exc:
            item["full_text_error"] = str(exc)
            item["retrieval"]["full_text_retrieved"] = False
            item["retrieval"]["full_text_extracted"] = False
            item["content_status"] = "inaccessible"
    elif arxiv_id:
        item["full_text_status"] = "not_requested"
    elif item.get("abstract"):
        item["content_status"] = "abstract_only"
    else:
        item["content_status"] = "metadata_only"
    return item
