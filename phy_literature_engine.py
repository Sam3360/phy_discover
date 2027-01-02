"""Scientific literature understanding for phy_discover.

Retrieves bibliographic metadata from arXiv and, where legally and technically
accessible, accessible HTML full text. Metadata-only searches are kept distinct
from text analysis. Extracted claims, equations, methods, uncertainties and
limitations are automatic, rule-based extractions; they are never treated as
verified scientific facts and the system never invents paper contents or claims
to have read inaccessible full text.
"""
from __future__ import annotations

import html as html_lib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any

import phy_knowledge_graph as kg


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LiteratureError(RuntimeError):
    """Raised when literature retrieval fails at the transport level."""


class _TextExtractor(HTMLParser):
    """Small dependency-free HTML to text extractor."""

    BLOCK_TAGS = {"p", "div", "section", "article", "li", "h1", "h2", "h3", "h4",
                  "h5", "h6", "br", "tr", "td", "th", "blockquote", "figcaption"}
    SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self._skip_depth = 0
        self.title = ""
        self._in_title = False
        self.headings = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if tag == "title":
            self._in_title = True
        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")
            if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                self.parts.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag == "title":
            self._in_title = False
        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._skip_depth:
            return
        if self._in_title:
            self.title += data
            return
        self.parts.append(data)

    def text(self):
        raw = "".join(self.parts)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        lines = [line for line in lines if line]
        return "\n".join(lines)


def html_to_text(payload):
    """Convert accessible HTML to plain text; returns (text, title)."""
    parser = _TextExtractor()
    parser.feed(payload)
    parser.close()
    return parser.text(), " ".join(parser.title.split())


_ARXIV_ID = re.compile(r"(?:abs/|pdf/|html/|e-print/)?(\d{4}\.\d{4,5})(?:v\d+)?")


def arxiv_id_from_url(url):
    if not url:
        return None
    match = _ARXIV_ID.search(str(url))
    return match.group(1) if match else None


HEADING_WORDS = (
    "abstract", "introduction", "background", "methods", "method", "methodology",
    "experimental", "experiment", "experiments", "setup", "results", "result",
    "discussion", "conclusions", "conclusion", "summary", "limitations",
    "references", "analysis", "model", "theory", "data",
)


def split_sections(text):
    """Split text into a dict of loosely detected section headings."""
    sections = {"document": []}
    current = "document"
    for line in str(text or "").splitlines():
        stripped = line.strip()
        candidate = stripped.strip("#*_ ").rstrip(":").strip().lower()
        words = candidate.split()
        if 1 <= len(words) <= 4 and any(
            candidate == heading or candidate.startswith(heading + " ")
            or candidate.endswith(" " + heading)
            for heading in HEADING_WORDS
        ) and len(stripped) <= 80:
            current = candidate
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(stripped)
    return {key: "\n".join(value).strip() for key, value in sections.items() if value}


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def split_sentences(text):
    sentences = []
    for block in str(text or "").splitlines():
        block = block.strip()
        if not block:
            continue
        for sentence in _SENTENCE_SPLIT.split(block):
            cleaned = " ".join(sentence.split())
            if 20 <= len(cleaned) <= 700:
                sentences.append(cleaned)
    return sentences


def _keyword_hits(sentence, patterns):
    lower = sentence.lower()
    return [pattern for pattern in patterns if re.search(pattern, lower)]


RESULT_CUES = (
    r"\bwe\s+(?:find|found|observe|observed|measure|measured|show|showed|demonstrate|demonstrated|report|reported)\b",
    r"\bresults?\s+(?:show|shows|indicate|indicates|suggest|suggests|reveal|reveals)\b",
    r"\b(?:is|are|was|were)\s+(?:consistent|inconsistent|comparable|higher|lower|larger|smaller|greater|less)\b",
    r"\b(?:increase[sd]?|decrease[sd]?|enhance[sd]?|suppress(?:es|ed)?|improve[sd]?|reproduce[sd]?)\b",
    r"\bwe\s+(?:do not|did not|cannot|could not)\s+(?:observe|find|detect|confirm|reproduce)\b",
    r"\b(?:agree[sd]?|disagree[sd]?|contradict[sd]?|conflict[s]?)\b",
    r"\b(?:consistent|inconsistent)\s+with\b",
    r"\b(?:ratio|proportional|scaling|scales?)\b",
)
METHOD_CUES = (
    r"\b(?:we|this (?:work|study|paper))\s+(?:use|used|employ|employed|apply|applied|perform|performed|measure|measured|simulate|simulated)\b",
    r"\b(?:experiment|measurement|apparatus|procedure|protocol|sample|instrument|detector|spectrometer|telescope|simulation)\b",
    r"\b(?:method|technique|setup|analysis)\b",
)
UNCERTAINTY_CUES = (
    r"\buncertaint(?:y|ies)\b", r"\berror\s+bars?\b", r"\bstatistical\s+error\b",
    r"\bsystematic\s+(?:error|uncertainty|effect)s?\b", r"\bconfidence\s+interval\b",
    r"\bstandard\s+deviation\b", r"\bsigma\b", r"±", r"\+/-",
    r"\b(?:p-value|significance level|chi-square|chi squared|reduced chi)\b",
)
LIMITATION_CUES = (
    r"\blimitation(?:s)?\b", r"\bwe\s+neglect(?:ed)?\b", r"\bdoes\s+not\s+account\b",
    r"\bdo\s+not\s+account\b", r"\bnot\s+(?:considered|included|tested|addressed)\b",
    r"\bfuture\s+work\b", r"\bcannot\s+(?:exclude|rule out|distinguish)\b",
    r"\bremains?\s+(?:unclear|unknown|open)\b", r"\bonly\s+(?:valid|applicable)\b",
)
ASSUMPTION_CUES = (
    r"\bassum(?:e|es|ed|ing|ption|ptions)\b", r"\bneglect(?:ing|ed|s)?\b",
    r"\bapproximat(?:e|ed|ion|ions)\b", r"\bunder\s+the\s+assumption\b",
    r"\bin\s+the\s+limit\b",
)
CONCLUSION_CUES = (r"\bconclud(?:e|es|ed|ing|sion)\b", r"\bin\s+summary\b", r"\bwe\s+have\s+shown\b")
QUANTITY_CUES = (
    r"\b\d+(?:\.\d+)?\s*(?:±|\+/-)?\s*(?:[eE][-+]?\d+)?\s*(?:[a-zA-Zµμ]+(?:/[a-zA-Z]+)?|%)",
    r"\b\d+(?:\.\d+)?\s*(?:±|\+/-)\s*\d+",
)

OPPOSITE_PAIRS = (
    ("increase", "decrease"), ("increases", "decreases"), ("increased", "decreased"),
    ("higher", "lower"), ("larger", "smaller"), ("greater", "less"),
    ("positive", "negative"), ("consistent", "inconsistent"), ("agree", "disagree"),
    ("supports", "contradicts"), ("support", "contradict"), ("enhance", "suppress"),
    ("enhances", "suppresses"), ("enhanced", "suppressed"), ("observed", "absent"),
    ("present", "absent"), ("stronger", "weaker"), ("faster", "slower"),
    ("reproduce", "cannot reproduce"), ("confirm", "refute"),
    ("do not observe", "observe"), ("did not observe", "observed"),
    ("did not find", "found"), ("cannot reproduce", "reproduce"),
)


class LiteratureEngine:
    """Searches literature metadata and extracts structured content where accessible."""

    def __init__(self, graph=None, search_client=None, opener=None):
        self.graph = graph
        self.search_client = search_client
        self.opener = opener or urllib.request.urlopen

    # -- retrieval --------------------------------------------------------

    def _search_metadata(self, query, max_results, timeout):
        if self.search_client is not None:
            return self.search_client.search(query, max_results=max_results, timeout=timeout)
        # Reuse the existing provider-metadata engine in phy_literature.
        from phy_literature import search_arxiv
        from datetime import datetime, timezone
        return {
            "papers": search_arxiv(query, max_results=max_results, timeout=timeout),
            "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "endpoint": "https://export.arxiv.org/api/query",
        }

    def search(self, query, max_results=5, live=True, field=None, timeout=12):
        """Retrieve arXiv metadata; this does not read or interpret paper contents."""
        base = {
            "query": query, "field": field, "live": bool(live),
            "retrieved_at": _utc_now(), "access": "metadata_only",
            "source": "arXiv API metadata", "verification_status": "retrieved_metadata",
            "note": "Metadata-only search. Titles/abstracts are not verified claims or paper analysis.",
        }
        if not live:
            base.update({"status": "not_requested", "papers": [],
                         "note": "Live literature retrieval was not requested; no paper data was retrieved."})
            return base
        try:
            payload = self._search_metadata(query, max_results, timeout)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            base.update({"status": "unavailable", "papers": [], "error": str(exc),
                         "note": "Literature retrieval failed; no paper content is claimed."})
            return base
        papers = []
        for paper in payload.get("papers", []) or []:
            url = paper.get("url", "")
            normalized = {
                "id": arxiv_id_from_url(url) or url,
                "title": paper.get("title", ""),
                "summary": paper.get("summary", paper.get("abstract", "")),
                "published": paper.get("published", ""),
                "year": (paper.get("published") or "")[:4],
                "url": url,
                "authors": list(paper.get("authors", []) or []),
                "source": paper.get("source", "arXiv API metadata"),
                "access": "metadata_only",
                "retrieved_at": payload.get("retrieved_at") or _utc_now(),
                "retrieval_method": "arxiv_atom_api",
                "verification_status": "retrieved_metadata",
            }
            papers.append(normalized)
            if self.graph is not None:
                kg.ingest_paper_metadata(self.graph, normalized, field=field)
        base.update({"status": "complete", "papers": papers,
                     "endpoint": payload.get("endpoint"),
                     "coverage": f"Up to {max_results} metadata records from arXiv; not a systematic review."})
        return base

    def fetch_full_text(self, paper, timeout=15, max_bytes=2_000_000):
        """Attempt to fetch legally accessible HTML full text. PDFs are not parsed."""
        url = paper.get("url") if isinstance(paper, dict) else str(paper)
        arxiv_id = arxiv_id_from_url(url)
        attempts = []
        if arxiv_id:
            candidates = [
                f"https://arxiv.org/html/{arxiv_id}",
                f"https://ar5iv.labs.arxiv.org/html/{arxiv_id}",
            ]
        elif isinstance(url, str) and url.startswith("https://") and url.lower().endswith((".txt", ".md")):
            candidates = [url]
        else:
            return {
                "available": False, "text": "", "attempted_urls": [],
                "reason": "No accessible HTML or plain-text full-text URL is known for this record. Metadata or abstract only.",
            }
        for candidate in candidates:
            parsed = urllib.parse.urlparse(candidate)
            if parsed.scheme != "https" or not parsed.netloc:
                continue
            attempts.append(candidate)
            try:
                request = urllib.request.Request(
                    candidate, headers={"User-Agent": "phy-discover/0.3 (literature research)"}
                )
                with self.opener(request, timeout=timeout) as response:
                    final_url = response.geturl() if hasattr(response, "geturl") else candidate
                    if urllib.parse.urlparse(final_url).scheme != "https":
                        continue
                    final_path = urllib.parse.urlparse(final_url).path.lower()
                    # arXiv redirects /html/<id> to /abs/<id> when HTML full text
                    # does not exist. Never present the abstract page as full text.
                    if "/abs/" in final_path or final_path.rstrip("/").endswith("/abs"):
                        attempts.append(f"{candidate} (redirected to abstract page {final_url})")
                        continue
                    raw = response.read(max_bytes + 1)
                if len(raw) > max_bytes:
                    return {"available": False, "text": "", "attempted_urls": attempts,
                            "reason": f"Full text exceeded the {max_bytes}-byte size limit."}
                text_payload = raw.decode("utf-8", errors="replace")
                content_type = ""
                if hasattr(response, "headers") and response.headers:
                    content_type = str(response.headers.get("Content-Type", "")).lower()
                if candidate.lower().endswith((".txt", ".md")) or "text/plain" in content_type:
                    text = "\n".join(" ".join(line.split()) for line in text_payload.splitlines() if line.strip())
                    title = ""
                else:
                    text, title = html_to_text(text_payload)
                if len(text) < 200:
                    continue
                return {
                    "available": True, "text": text, "title": title,
                    "url": final_url, "source_url": candidate,
                    "retrieved_at": _utc_now(), "access": "full_text_html",
                    "attempted_urls": attempts,
                    "note": "Accessible HTML full text retrieved. Extraction is rule-based and unreviewed.",
                }
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                attempts.append(f"{candidate} ({type(exc).__name__}: {exc})")
                continue
        return {
            "available": False, "text": "", "attempted_urls": attempts,
            "reason": "Accessible HTML full text could not be retrieved; only metadata or abstract is available.",
        }

    # -- extraction -------------------------------------------------------

    def extract(self, text, paper=None, field=None, access="full_text_html"):
        """Extract structured, unreviewed content from accessible text."""
        paper = dict(paper or {})
        text = str(text or "")
        sections = split_sections(text)
        sentences = split_sentences(text)
        equations = []
        for pattern in (
            r"\$\$(.+?)\$\$", r"\\\[(.+?)\\\]", r"\\\((.+?)\\\)",
            r"\\begin\{equation\*?\}(.+?)\\end\{equation\*?\}",
            r"(?<!\$)\$([^$\n]{3,200})\$(?!\$)",
        ):
            for match in re.findall(pattern, text, flags=re.S):
                cleaned = " ".join(str(match).split())
                if cleaned and cleaned not in equations and len(equations) < 40:
                    equations.append(cleaned)
        methods, results, uncertainties, statistics, limitations, assumptions, conclusions = [], [], [], [], [], [], []
        for sentence in sentences:
            lower = sentence.lower()
            if _keyword_hits(sentence, METHOD_CUES) and len(methods) < 15:
                methods.append(sentence)
            if _keyword_hits(sentence, UNCERTAINTY_CUES) and len(uncertainties) < 15:
                uncertainties.append(sentence)
            if _keyword_hits(sentence, (r"\bstatistic(?:al|s)?\b", r"\bsignifican(?:ce|t)\b", r"\bchi-square\b", r"\bp-value\b", r"\bregression\b", r"\bconfidence\b")) and len(statistics) < 15:
                statistics.append(sentence)
            if _keyword_hits(sentence, LIMITATION_CUES) and len(limitations) < 15:
                limitations.append(sentence)
            if _keyword_hits(sentence, ASSUMPTION_CUES) and len(assumptions) < 15:
                cleaned = re.sub(r"^(?:we|the authors?)\s+", "", sentence, flags=re.I)
                assumptions.append(cleaned)
            if _keyword_hits(sentence, CONCLUSION_CUES) and len(conclusions) < 10:
                conclusions.append(sentence)
            if _keyword_hits(sentence, RESULT_CUES) and len(results) < 20:
                results.append(sentence)
        claims = []
        seen_claim_text = set()
        for index, sentence in enumerate(sentences):
            if len(claims) >= 25:
                break
            lower = sentence.lower()
            if sentence.endswith("?") or lower.startswith(("figure", "table", "fig.")):
                continue
            result_hit = _keyword_hits(sentence, RESULT_CUES)
            quantity_hit = _keyword_hits(sentence, QUANTITY_CUES)
            if not result_hit and not quantity_hit:
                continue
            # Prefer sentences with an explicit result cue, or a numeric result with a unit.
            if not result_hit and not quantity_hit:
                continue
            if len(sentence) < 40:
                continue
            key = sentence.lower()[:160]
            if key in seen_claim_text:
                continue
            seen_claim_text.add(key)
            if quantity_hit and result_hit:
                kind = "quantitative_result"
                confidence = 0.5
            elif quantity_hit:
                kind = "measurement_statement"
                confidence = 0.4
            else:
                kind = "result_claim"
                confidence = 0.4
            if any(pair[0] in lower or pair[1] in lower for pair in OPPOSITE_PAIRS):
                confidence = min(0.6, confidence + 0.05)
            claim_assumptions = [
                item for item in assumptions if item[:80].lower() in lower
                or any(word in lower for word in ("assum", "neglect", "approxim"))
            ]
            claims.append({
                "text": sentence, "sentence_index": index, "kind": kind,
                "confidence": confidence, "extraction_status": "automatically_extracted",
                "equations": [eq for eq in equations if eq[:20] in sentence][:3],
                "assumptions": claim_assumptions[:3],
                "topic_terms": [
                    word for word in re.findall(r"[a-z][a-z0-9-]{2,}", lower)
                    if word not in {"the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "our", "their", "which", "have", "has", "been", "into", "than", "also", "can", "may"}
                ][:25],
            })
        references = []
        for key, value in sections.items():
            if "reference" in key or "bibliograph" in key:
                for line in value.splitlines():
                    line = line.strip()
                    if len(line) >= 20:
                        references.append(line[:300])
                        if len(references) >= 30:
                            break
        return {
            "paper": paper, "field": field, "access": access,
            "full_text_available": access in ("full_text_html", "full_text_text", "supplied_text"),
            "analysis_scope": (
                "Accessible text analysed with rule-based extraction; results are automatically extracted and unreviewed."
                if access in ("full_text_html", "full_text_text", "supplied_text")
                else "Only abstract/metadata analysed; this is not full paper analysis."
            ),
            "retrieved_at": _utc_now(),
            "title": paper.get("title", ""),
            "url": paper.get("url", ""),
            "claims": claims, "equations": equations, "methods": methods,
            "results": results, "uncertainties": uncertainties, "statistics": statistics,
            "limitations": limitations, "assumptions": assumptions,
            "conclusions": conclusions, "references": references,
            "section_names": sorted(sections.keys()),
            "text_length": len(text),
            "extraction": {
                "method": "rule_based_sentence_patterns",
                "claims_are_unverified": True,
                "note": "Extracted content can contain false positives or miss context; original source must be checked.",
            },
            "verification_status": "automatically_extracted",
        }

    def analyze_paper(self, paper, field=None, live=True, text=None, ingest=True):
        """Analyse one paper: accessible full text if available, otherwise abstract."""
        paper = dict(paper or {})
        full_text = None
        if text is not None:
            access = "supplied_text"
            analysis = self.extract(text, paper=paper, field=field, access=access)
            analysis["full_text_retrieval"] = {
                "available": True, "source": "caller-supplied text",
                "note": "The caller supplied the text; provenance of that text is the caller's responsibility.",
            }
        else:
            if live:
                retrieved = self.fetch_full_text(paper)
            else:
                retrieved = {"available": False, "text": "", "attempted_urls": [],
                             "reason": "Live full-text retrieval disabled."}
            if retrieved.get("available"):
                full_text = retrieved["text"]
                paper.setdefault("url", retrieved.get("url", ""))
                analysis = self.extract(full_text, paper=paper, field=field, access="full_text_html")
                analysis["full_text_retrieval"] = {
                    "available": True, "url": retrieved.get("url"),
                    "attempted_urls": retrieved.get("attempted_urls", []),
                    "note": retrieved.get("note"),
                }
            elif paper.get("summary") or paper.get("abstract"):
                abstract = paper.get("summary") or paper.get("abstract") or ""
                analysis = self.extract(abstract, paper=paper, field=field, access="abstract_only")
                analysis["full_text_available"] = False
                analysis["full_text_retrieval"] = retrieved or {
                    "available": False, "reason": "No accessible full text."}
                analysis["analysis_scope"] = (
                    "Only the abstract/metadata was analysed; this is not full paper analysis. "
                    "Full text was inaccessible or not requested."
                )
            else:
                analysis = {
                    "paper": paper, "field": field, "access": "metadata_only",
                    "full_text_available": False, "title": paper.get("title", ""),
                    "url": paper.get("url", ""), "retrieved_at": _utc_now(),
                    "claims": [], "equations": [], "methods": [], "results": [],
                    "uncertainties": [], "statistics": [], "limitations": [],
                    "assumptions": [], "conclusions": [], "references": [],
                    "analysis_scope": "Metadata only; no abstract or full text was available for analysis.",
                    "full_text_retrieval": retrieved or {"available": False},
                    "verification_status": "metadata_only",
                }
        if ingest and self.graph is not None:
            ingestion = kg.ingest_literature_analysis(self.graph, analysis)
            analysis["graph_ingestion"] = ingestion
        return analysis

    # -- comparison -------------------------------------------------------

    @staticmethod
    def _claim_terms(claim):
        text = str(claim.get("text", "")).lower()
        tokens = re.findall(r"[a-z][a-z0-9-]{3,}", text)
        stop = {
            "that", "this", "with", "from", "were", "have", "been", "which", "also",
            "using", "used", "into", "than", "more", "less", "show", "shows", "found",
            "results", "result", "observed", "measure", "measured", "between", "their",
            "these", "those", "there", "where", "when", "while", "under", "over",
        }
        return {word for word in tokens if word not in stop}

    def compare_analyses(self, first, second):
        """Compare two paper analyses for agreement, disagreement or different regimes.

        This is a heuristic screen over automatically extracted sentences, not a
        verified determination of scientific disagreement.
        """
        paper_a, paper_b = first.get("paper", {}), second.get("paper", {})
        comparisons = []
        for claim_a in first.get("claims", []):
            terms_a = self._claim_terms(claim_a)
            if len(terms_a) < 3:
                continue
            for claim_b in second.get("claims", []):
                terms_b = self._claim_terms(claim_b)
                shared = terms_a & terms_b
                union = terms_a | terms_b
                if len(shared) < 3 or len(shared) / max(1, len(union)) < 0.12:
                    continue
                lower_a, lower_b = claim_a["text"].lower(), claim_b["text"].lower()
                opposite = None
                for positive, negative in OPPOSITE_PAIRS:
                    if (positive in lower_a and negative in lower_b) or (
                            negative in lower_a and positive in lower_b):
                        opposite = (positive, negative)
                        break
                if opposite is None:
                    continue
                # Same sentence pattern in both claims could be a false positive if the
                # opposing word modifies different shared terms; label as candidate.
                assumptions_a = claim_a.get("assumptions", []) or first.get("assumptions", [])[:2]
                assumptions_b = claim_b.get("assumptions", []) or second.get("assumptions", [])[:2]
                comparisons.append({
                    "status": "unresolved_candidate_disagreement",
                    "assessment": "candidate_disagreement_requires_source_review",
                    "explanation": (
                        f"Automatically extracted claims share topic terms ({', '.join(sorted(shared))[:160]}) "
                        f"and use opposing directional terms ({opposite[0]} vs {opposite[1]}). This is a "
                        "heuristic candidate disagreement, not a verified contradiction."
                    ),
                    "claim_a": {"text": claim_a["text"], "source": paper_a.get("url", ""),
                                "title": paper_a.get("title", "")},
                    "claim_b": {"text": claim_b["text"], "source": paper_b.get("url", ""),
                                "title": paper_b.get("title", "")},
                    "shared_topic_terms": sorted(shared)[:20],
                    "opposing_terms": list(opposite),
                    "assumptions_a": assumptions_a, "assumptions_b": assumptions_b,
                    "methods_a": first.get("methods", [])[:3],
                    "methods_b": second.get("methods", [])[:3],
                    "uncertainties_a": first.get("uncertainties", [])[:2],
                    "uncertainties_b": second.get("uncertainties", [])[:2],
                    "limitations_a": first.get("limitations", [])[:3],
                    "limitations_b": second.get("limitations", [])[:3],
                    "regime_comparison": (
                        "Not resolved automatically. Check whether the papers study different physical regimes, "
                        "assumptions, methods or uncertainty levels before calling this a genuine conflict."
                    ),
                    "needed_observation": (
                        "A measurement in a common, explicitly stated regime with comparable uncertainty "
                        "and method, or a direct comparison by the original authors."
                    ),
                    "requires_human_review": True,
                    "verification_status": "automatically_extracted",
                })
                if len(comparisons) >= 20:
                    return comparisons
        return comparisons
