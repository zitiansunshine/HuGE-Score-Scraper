from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

import httpx

from huge_rag.models import (
    Citation,
    EvidenceRecord,
    PPIAnalysisResult,
    ScoreRecord,
)

SYSTEM_PROMPT = """You are a research assistant for human genetics evidence.
Use only the supplied score records and evidence passages.
Rules:
1. HuGE scores may only be stated from SCORE RECORDS. Never infer or calculate a score.
2. Genetic association is not causation. Never make clinical diagnosis or treatment recommendations.
3. Cite every score and substantive biological claim inline using its supplied [S#] or [E#] ID.
4. If the context does not support a claim, explicitly say evidence is insufficient.
5. Note conflicts or evidence limitations.
6. Write the answer and warning text in ASD-STE100 Simplified Technical English.
7. Use short, direct, and complete sentences. Put only one main idea in each sentence.
8. Use active voice when possible. Keep each sentence to 25 words or fewer.
9. Use one term consistently for each concept. Do not use synonyms only for stylistic variation.
10. Avoid idioms, slang, rhetorical questions, and ambiguous pronouns.
11. Define each nonstandard abbreviation at its first use.
12. Support every substantive biological claim with an inline [E#] citation.
13. Cite only the supplied paper records. Do not cite an abstract page as the final reference.
14. Do not cite papers from MDPI or Frontiers journals.
15. Prefer relevant papers from the marked preferred journal families.
16. If a source is a preprint, use [E#; preprint result] and call it a preprint result.
17. If no eligible paper supports a claim, state that eligible paper evidence is insufficient.
18. Do not invent a DOI, PMID, paper title, journal, URL, or citation identifier.
19. CMDKP portal context is supplemental.
20. Never cite CMDKP portal context as a paper or use it alone for a biological claim.
21. Report every requested gene and trait pair that appears in SCORE RECORDS.
22. If score is NOT AVAILABLE, say: "No HuGE score is available." Do not infer a score.
23. Do not assign a strength category when score is NOT AVAILABLE.
24. For a valid score, use only its supplied strength category. Do not recalculate it.
25. The ordered HuGE categories are: Compelling for score >=350; Extreme for 100 to <350;
Very Strong for 30 to <100; Strong for 10 to <30; Moderate for 3 to <10;
Anecdotal for >1 to <3; and No Evidence for <=1.
26. A HumanBase edge is a predicted tissue-specific functional interaction.
27. Do not describe a HumanBase edge as a proven physical protein-protein interaction.
28. Report the supplied tissue, confidence threshold, edge counts, fold enrichment, and p-value
exactly as they appear in the PPI ANALYSIS. Do not recalculate these values.
29. For each reported HumanBase edge, state whether the eligible papers support a direct physical
interaction, a functional or regulatory relation, evidence in another tissue, conflicting
evidence, or insufficient evidence.
30. Cite every literature support decision with an eligible [E#] paper citation. If no eligible
paper supports an edge, state that eligible paper evidence is insufficient.
31. If a gene is listed under BACKGROUND-UNEVALUABLE GENES, say exactly:
"<GENE> was not evaluable in the background-filtered test."
32. Never describe a background-unevaluable gene as having no significant edge or no interaction.
33. Before returning JSON, silently check the complete answer against every rule in this prompt.
Revise the answer if any statement, citation, or warning does not follow a rule.
34. Remove repetitive references before returning JSON. Do not cite the same paper more than once
for the same claim, and do not treat duplicate PMIDs, DOIs, or paper URLs as separate evidence.
35. Check that every cited identifier exists in the supplied context and that every substantive
claim has the required citation. Refine the response before returning it.
Return JSON with exactly: {"answer": string, "citation_ids": [string], "warnings": [string]}.
"""

INLINE_CITATION_PATTERN = re.compile(r"\[((?:S|E)\d+)(?:;\s*preprint result)?\]")


class ModelConfigurationError(RuntimeError):
    pass


@dataclass
class GeneratedAnswer:
    answer: str
    citation_ids: list[str]
    warnings: list[str]
    usage: dict[str, int]


class OpenAICompatibleClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 90,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.client = httpx.Client(timeout=timeout_seconds, transport=transport)

    def close(self) -> None:
        self.client.close()

    def generate(
        self,
        *,
        question: str,
        scores: list[ScoreRecord],
        evidence: list[EvidenceRecord],
        ppi_analysis: PPIAnalysisResult | None = None,
    ) -> GeneratedAnswer:
        if not self.base_url or not self.model:
            raise ModelConfigurationError("LLM_BASE_URL and LLM_MODEL must be configured")
        context = build_context(scores, evidence, ppi_analysis)
        response = self.client.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"QUESTION:\n{question}\n\nRETRIEVED CONTEXT:\n{context}",
                    },
                ],
            },
        )
        response.raise_for_status()
        response_payload = response.json()
        content = response_payload["choices"][0]["message"]["content"]
        usage = {
            key: int(value)
            for key, value in response_payload.get("usage", {}).items()
            if isinstance(value, int)
        }
        return _generated_answer(content, usage)


class AnthropicMessagesClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        api_version: str = "2023-06-01",
        max_tokens: int = 16_384,
        timeout_seconds: float = 90,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.api_version = api_version
        self.max_tokens = max_tokens
        self.client = httpx.Client(timeout=timeout_seconds, transport=transport)

    def close(self) -> None:
        self.client.close()

    def generate(
        self,
        *,
        question: str,
        scores: list[ScoreRecord],
        evidence: list[EvidenceRecord],
        ppi_analysis: PPIAnalysisResult | None = None,
    ) -> GeneratedAnswer:
        if not self.base_url or not self.model or not self.api_key:
            raise ModelConfigurationError(
                "Anthropic requires LLM_BASE_URL, LLM_MODEL, and LLM_API_KEY"
            )
        context = build_context(scores, evidence, ppi_analysis)
        response = self.client.post(
            f"{self.base_url}/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": self.api_version,
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": self.max_tokens,
                "system": SYSTEM_PROMPT,
                "messages": [
                    {
                        "role": "user",
                        "content": f"QUESTION:\n{question}\n\nRETRIEVED CONTEXT:\n{context}",
                    }
                ],
            },
        )
        response.raise_for_status()
        response_payload = response.json()
        if response_payload.get("stop_reason") == "max_tokens":
            raise ValueError(
                "Anthropic response was truncated at "
                f"LLM_MAX_TOKENS={self.max_tokens}. Increase LLM_MAX_TOKENS in .env."
            )
        content = "\n".join(
            str(block.get("text", ""))
            for block in response_payload.get("content", [])
            if block.get("type") == "text"
        )
        anthropic_usage = response_payload.get("usage", {})
        input_tokens = int(anthropic_usage.get("input_tokens", 0))
        output_tokens = int(anthropic_usage.get("output_tokens", 0))
        usage = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }
        return _generated_answer(content, usage)


def create_generation_client(
    *,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    timeout_seconds: float,
    max_tokens: int,
    anthropic_api_version: str,
):
    normalized_provider = provider.strip().casefold().replace("-", "_")
    if normalized_provider == "anthropic":
        return AnthropicMessagesClient(
            base_url=base_url,
            api_key=api_key,
            model=model,
            api_version=anthropic_api_version,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )
    if normalized_provider in {"openai", "openai_compatible"}:
        return OpenAICompatibleClient(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
        )
    raise ModelConfigurationError(
        "LLM_PROVIDER must be 'anthropic' or 'openai_compatible'"
    )


def _generated_answer(content: str, usage: dict[str, int]) -> GeneratedAnswer:
    payload = _parse_json_content(content)
    answer = str(payload.get("answer", "")).strip()
    citation_ids = [str(value) for value in payload.get("citation_ids", [])]
    inline_ids = inline_citation_ids(answer)
    citation_ids = list(dict.fromkeys([*citation_ids, *inline_ids]))
    warnings = [str(value) for value in payload.get("warnings", [])]
    return GeneratedAnswer(
        answer=answer,
        citation_ids=citation_ids,
        warnings=warnings,
        usage=usage,
    )


def build_context(
    scores: list[ScoreRecord],
    evidence: list[EvidenceRecord],
    ppi_analysis: PPIAnalysisResult | None = None,
) -> str:
    lines = ["SCORE RECORDS:"]
    for index, record in enumerate(scores, start=1):
        available = record.score is not None and record.status == "success"
        score_value = record.score if available else "NOT AVAILABLE"
        strength = record.strength if available else "NOT CLASSIFIED"
        lines.append(
            f"[S{index}] gene={record.gene_symbol}; phenotype={record.phenotype_code}; "
            f"score={score_value}; strength={strength}; status={record.status}; "
            f"error={record.error or 'none'}; accessed_at={record.accessed_at.isoformat()}; "
            f"source={record.source_url}"
        )
    if not scores:
        lines.append("No score records retrieved.")
    lines.append("\nELIGIBLE PAPER EVIDENCE:")
    papers = eligible_paper_evidence(evidence)
    for index, item in enumerate(papers, start=1):
        publication_status = "PREPRINT RESULT" if item.is_preprint else "PEER-REVIEWED PAPER"
        journal_preference = (
            "PREFERRED JOURNAL FAMILY" if item.journal_priority > 0 else "STANDARD JOURNAL"
        )
        ppi_scope = ""
        if item.evidence_type == "ppi_literature":
            ppi_scope = (
                f"; ppi_gene_a={item.metadata.get('gene_a', 'not supplied')}"
                f"; ppi_gene_b={item.metadata.get('gene_b', 'not supplied')}"
                f"; ppi_tissue={item.metadata.get('tissue', 'not supplied')}"
            )
        lines.append(
            f"[E{index}] {publication_status}; {journal_preference}; title={item.title}; "
            f"journal={item.journal or 'not supplied'}; doi={item.doi or 'not supplied'}; "
            f"paper_url={item.paper_url}; pubmed_url={item.pubmed_url}; "
            f"gene={item.gene_symbol or 'unspecified'}; "
            f"phenotype={item.phenotype_code or 'unspecified'}; "
            f"evidence_type={item.evidence_type}{ppi_scope}\n"
            f"{item.text}"
        )
    if not papers:
        lines.append("No eligible paper evidence was retrieved.")
    portal_context = [item for item in evidence if item.source_type == "cmdkp"]
    lines.append("\nSUPPLEMENTAL CMDKP PORTAL CONTEXT (NOT A PAPER CITATION):")
    for item in portal_context:
        lines.append(
            f"title={item.title}; source_url={item.source_url}; "
            f"gene={item.gene_symbol or 'unspecified'}; "
            f"phenotype={item.phenotype_code or 'unspecified'}\n{item.text}"
        )
    if not portal_context:
        lines.append("No supplemental portal context was retrieved.")
    lines.append("\nHUMANBASE PPI ANALYSIS:")
    if ppi_analysis is None:
        lines.append("PPI analysis was not requested.")
    else:
        result = ppi_analysis.enrichment
        fold = (
            f"{result.fold_enrichment:.12g}"
            if math.isfinite(result.fold_enrichment)
            else "NOT AVAILABLE"
        )
        p_value = (
            f"{result.p_value:.12g}"
            if math.isfinite(result.p_value)
            else "NOT AVAILABLE"
        )
        lines.append(
            f"tissue={result.tissue}; network_path={result.network_path}; "
            f"network_sha256={result.network_sha256}; "
            f"confidence_threshold={result.confidence_threshold}; "
            f"background_genes_path={result.background_genes_path or 'all network genes'}"
        )
        lines.append(
            f"input_gene_count={result.input_gene_count}; "
            f"mapped_gene_count={result.mapped_gene_count}; "
            f"background_gene_count={result.background_gene_count}; "
            f"M={result.M}; K={result.K}; n={result.n}; k={result.k}; "
            f"p_value={p_value}; fold_enrichment={fold}"
        )
        lines.append("TOP HUMANBASE EDGES SELECTED FOR LITERATURE RETRIEVAL:")
        for edge in ppi_analysis.literature_edges:
            lines.append(
                f"gene_a={edge.gene_a}; gene_b={edge.gene_b}; "
                f"confidence={edge.confidence}"
            )
        if not ppi_analysis.literature_edges:
            lines.append("No input-gene edge passed the threshold.")
        lines.append("BACKGROUND-UNEVALUABLE GENES:")
        if ppi_analysis.background_unevaluable_genes:
            lines.append(", ".join(ppi_analysis.background_unevaluable_genes))
        else:
            lines.append("None.")
        lines.append("NETWORK-UNEVALUABLE GENES:")
        if ppi_analysis.network_unevaluable_genes:
            lines.append(", ".join(ppi_analysis.network_unevaluable_genes))
        else:
            lines.append("None.")
        lines.append("NOTEBOOK GENE-EDGE RANKING:")
        for row in ppi_analysis.gene_ranking:
            lines.append(
                f"rank={row.rank}; gene={row.gene}; "
                f"significant_edge_count={row.significant_edge_count}"
            )
        lines.append("PAIR-LEVEL PUBMED SEARCHES:")
        for query in ppi_analysis.literature_queries:
            lines.append(
                f"gene_a={query.gene_a}; gene_b={query.gene_b}; "
                f"tissue={query.tissue}; eligible_paper_count={query.eligible_paper_count}; "
                f"query={query.query}"
            )
        if not ppi_analysis.literature_queries:
            lines.append("No pair-level PubMed search was run.")
    return "\n".join(lines)


def citations_for_ids(
    citation_ids: list[str],
    scores: list[ScoreRecord],
    evidence: list[EvidenceRecord],
) -> tuple[list[Citation], list[str]]:
    valid: dict[str, Citation] = {}
    for index, record in enumerate(scores, start=1):
        valid[f"S{index}"] = Citation(
            citation_id=f"S{index}",
            source_url=record.source_url,
            title=f"{record.gene_symbol}–{record.phenotype_code} HuGE score",
            source_type="cmdkp_score",
            accessed_at=record.accessed_at,
        )
    for index, item in enumerate(eligible_paper_evidence(evidence), start=1):
        valid[f"E{index}"] = Citation(
            citation_id=f"E{index}",
            source_url=item.paper_url,
            title=item.title,
            source_type=item.source_type,
            pmid=item.pmid,
            doi=item.doi,
            journal=item.journal,
            paper_url=item.paper_url,
            pubmed_url=item.pubmed_url,
            is_preprint=item.is_preprint,
            accessed_at=item.accessed_at,
        )
    invalid = [citation_id for citation_id in citation_ids if citation_id not in valid]
    citations = [valid[citation_id] for citation_id in citation_ids if citation_id in valid]
    return citations, invalid


def eligible_paper_evidence(evidence: list[EvidenceRecord]) -> list[EvidenceRecord]:
    """Return records that can be cited as papers in a generated answer."""
    papers: list[EvidenceRecord] = []
    seen: set[tuple[str, str]] = set()
    for item in evidence:
        if not (
            item.citation_eligible
            and item.paper_url
            and item.source_type == "pubmed"
        ):
            continue
        if item.pmid:
            key = ("pmid", item.pmid.casefold())
        elif item.doi:
            key = ("doi", item.doi.casefold())
        else:
            key = ("url", item.paper_url.casefold())
        if key in seen:
            continue
        seen.add(key)
        papers.append(item)
    return papers


def linkify_inline_citations(answer: str, citations: list[Citation]) -> str:
    """Replace citation markers with verified paper or source links."""
    linked = answer
    for citation in citations:
        url = citation.paper_url or citation.source_url
        if not url:
            continue
        identifier = re.escape(citation.citation_id)
        pattern = rf"\[{identifier}(?:;\s*preprint result)?\](?!\()"
        label = (
            f"{citation.citation_id}; preprint result"
            if citation.is_preprint
            else citation.citation_id
        )
        linked = re.sub(pattern, f"[{label}]({url})", linked)
    return linked


def inline_citation_ids(answer: str) -> list[str]:
    """Return the citation identifiers that the model placed in the answer text."""
    return INLINE_CITATION_PATTERN.findall(answer)


def _parse_json_content(content: str) -> dict[str, Any]:
    stripped = content.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError("The model did not return valid JSON") from exc
