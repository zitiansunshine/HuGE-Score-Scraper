from __future__ import annotations

import html
from datetime import UTC, date, datetime
from xml.etree import ElementTree

import httpx

from huge_rag.documents import content_hash
from huge_rag.models import DocumentRecord
from huge_rag.normalization import normalized_terms
from huge_rag.publication_policy import evaluate_publication

NCBI_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def build_pubmed_query(
    gene: str,
    phenotype_label: str,
    *,
    gene_aliases: list[str] | None = None,
    phenotype_synonyms: list[str] | None = None,
) -> str:
    gene_terms = " OR ".join(
        f'"{term}"[Title/Abstract]' for term in normalized_terms(gene, gene_aliases)
    )
    phenotype_terms = " OR ".join(
        f'"{term}"[Title/Abstract]'
        for term in normalized_terms(phenotype_label, phenotype_synonyms)
    )
    return f"({gene_terms}) AND ({phenotype_terms})"


def build_ppi_pubmed_query(gene_a: str, gene_b: str, tissue: str) -> str:
    """Build a paper query for a gene pair and its tissue context."""
    gene_a_terms = " OR ".join(
        f'"{term}"[Title/Abstract]' for term in normalized_terms(gene_a)
    )
    gene_b_terms = " OR ".join(
        f'"{term}"[Title/Abstract]' for term in normalized_terms(gene_b)
    )
    interaction_terms = " OR ".join(
        [
            "interaction[Title/Abstract]",
            "interacts[Title/Abstract]",
            "binding[Title/Abstract]",
            "complex[Title/Abstract]",
            "regulates[Title/Abstract]",
            "regulation[Title/Abstract]",
        ]
    )
    tissue_term = f'"{tissue.strip()}"[Title/Abstract]'
    return (
        f"({gene_a_terms}) AND ({gene_b_terms}) AND "
        f"(({interaction_terms}) OR {tissue_term})"
    )


class PubMedClient:
    def __init__(
        self,
        *,
        email: str,
        api_key: str = "",
        timeout_seconds: float = 60,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.email = email
        self.api_key = api_key
        self.client = httpx.Client(timeout=timeout_seconds, transport=transport)

    def close(self) -> None:
        self.client.close()

    def search_and_fetch(
        self,
        *,
        gene: str,
        phenotype_code: str,
        phenotype_label: str,
        gene_aliases: list[str] | None = None,
        phenotype_synonyms: list[str] | None = None,
        maximum: int = 200,
    ) -> list[DocumentRecord]:
        query = build_pubmed_query(
            gene,
            phenotype_label,
            gene_aliases=gene_aliases,
            phenotype_synonyms=phenotype_synonyms,
        )
        common = {"tool": "huge-score-rag", "email": self.email}
        if self.api_key:
            common["api_key"] = self.api_key
        search_response = self.client.get(
            f"{NCBI_BASE_URL}/esearch.fcgi",
            params={
                **common,
                "db": "pubmed",
                "term": query,
                "retmode": "json",
                "retmax": min(max(maximum, 1), 10_000),
                "sort": "relevance",
            },
        )
        search_response.raise_for_status()
        pmids = list(dict.fromkeys(search_response.json()["esearchresult"].get("idlist", [])))
        if not pmids:
            return []
        documents: list[DocumentRecord] = []
        for start in range(0, len(pmids), 200):
            fetch_response = self.client.get(
                f"{NCBI_BASE_URL}/efetch.fcgi",
                params={
                    **common,
                    "db": "pubmed",
                    "id": ",".join(pmids[start : start + 200]),
                    "retmode": "xml",
                },
            )
            fetch_response.raise_for_status()
            documents.extend(
                parse_pubmed_xml(
                    fetch_response.text,
                    gene=gene,
                    phenotype_code=phenotype_code,
                    search_query=query,
                )
            )
        unique = {document.source_id: document for document in documents}
        return list(unique.values())

    def search_and_fetch_interaction(
        self,
        *,
        gene_a: str,
        gene_b: str,
        tissue: str,
        phenotype_code: str,
        maximum: int = 20,
    ) -> tuple[list[DocumentRecord], str]:
        query = build_ppi_pubmed_query(gene_a, gene_b, tissue)
        common = {"tool": "huge-score-rag", "email": self.email}
        if self.api_key:
            common["api_key"] = self.api_key
        search_response = self.client.get(
            f"{NCBI_BASE_URL}/esearch.fcgi",
            params={
                **common,
                "db": "pubmed",
                "term": query,
                "retmode": "json",
                "retmax": min(max(maximum, 1), 10_000),
                "sort": "relevance",
            },
        )
        search_response.raise_for_status()
        pmids = list(
            dict.fromkeys(search_response.json()["esearchresult"].get("idlist", []))
        )
        if not pmids:
            return [], query
        documents: list[DocumentRecord] = []
        for start in range(0, len(pmids), 200):
            fetch_response = self.client.get(
                f"{NCBI_BASE_URL}/efetch.fcgi",
                params={
                    **common,
                    "db": "pubmed",
                    "id": ",".join(pmids[start : start + 200]),
                    "retmode": "xml",
                },
            )
            fetch_response.raise_for_status()
            parsed = parse_pubmed_xml(
                fetch_response.text,
                gene=gene_a,
                phenotype_code=phenotype_code,
                search_query=query,
            )
            for document in parsed:
                documents.append(
                    document.model_copy(
                        update={
                            "source_id": (
                                f"pubmed-ppi:{document.pmid}:{gene_a}:"
                                f"{gene_b}:{phenotype_code}"
                            ),
                            "evidence_type": "ppi_literature",
                            "metadata": {
                                **document.metadata,
                                "gene_a": gene_a,
                                "gene_b": gene_b,
                                "tissue": tissue,
                            },
                        }
                    )
                )
        unique = {document.source_id: document for document in documents}
        return list(unique.values()), query


def parse_pubmed_xml(
    xml_text: str,
    *,
    gene: str,
    phenotype_code: str,
    search_query: str,
    accessed_at: datetime | None = None,
) -> list[DocumentRecord]:
    root = ElementTree.fromstring(xml_text)
    documents: list[DocumentRecord] = []
    access_time = accessed_at or datetime.now(UTC)
    for article in root.findall(".//PubmedArticle"):
        pmid = _text(article.find(".//MedlineCitation/PMID"))
        title = _element_text(article.find(".//ArticleTitle"))
        abstract_parts = []
        for node in article.findall(".//Abstract/AbstractText"):
            label = node.attrib.get("Label")
            text = _element_text(node)
            if text:
                abstract_parts.append(f"{label}: {text}" if label else text)
        abstract = "\n\n".join(abstract_parts)
        if not pmid or not title or not abstract:
            continue
        publication_date = _publication_date(article)
        article_ids = {
            node.attrib.get("IdType", "").lower(): _element_text(node)
            for node in article.findall(".//PubmedData/ArticleIdList/ArticleId")
        }
        doi = article_ids.get("doi")
        pmcid = article_ids.get("pmc")
        journal = _text(article.find(".//Article/Journal/Title"))
        publisher = _text(article.find(".//Article/Journal/Publisher/PublisherName"))
        publication_types = [
            _element_text(node)
            for node in article.findall(".//Article/PublicationTypeList/PublicationType")
            if _element_text(node)
        ]
        decision = evaluate_publication(
            doi=doi,
            pmcid=pmcid,
            journal=journal,
            publisher=publisher,
            publication_types=publication_types,
        )
        if not decision.eligible:
            continue
        pubmed_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        documents.append(
            DocumentRecord(
                source_id=f"pubmed:{pmid}",
                source_type="pubmed",
                title=title,
                content=abstract,
                source_url=decision.paper_url,
                gene_symbol=gene,
                phenotype_code=phenotype_code,
                evidence_type="publication_paper",
                pmid=pmid,
                doi=doi,
                pmcid=pmcid,
                journal=journal,
                publisher=publisher,
                publication_types=publication_types,
                paper_url=decision.paper_url,
                pubmed_url=pubmed_url,
                is_preprint=decision.is_preprint,
                journal_priority=decision.journal_priority,
                citation_eligible=True,
                publication_date=publication_date,
                accessed_at=access_time,
                search_query=search_query,
                metadata={
                    "journal": journal,
                    "doi": doi,
                    "pmcid": pmcid,
                    "paper_url": decision.paper_url,
                    "pubmed_url": pubmed_url,
                    "publication_types": publication_types,
                    "is_preprint": decision.is_preprint,
                    "journal_priority": decision.journal_priority,
                    "content_basis": "pubmed_indexed_summary",
                },
                content_hash=content_hash(f"{title}\n{abstract}"),
            )
        )
    return documents


def _text(node: ElementTree.Element | None) -> str:
    return "" if node is None or node.text is None else node.text.strip()


def _element_text(node: ElementTree.Element | None) -> str:
    if node is None:
        return ""
    return html.unescape("".join(node.itertext())).strip()


def _publication_date(article: ElementTree.Element) -> date | None:
    node = article.find(".//Article/Journal/JournalIssue/PubDate")
    if node is None:
        return None
    year_text = _text(node.find("Year"))
    if not year_text:
        medline_date = _text(node.find("MedlineDate"))
        year_text = medline_date[:4] if len(medline_date) >= 4 else ""
    try:
        year = int(year_text)
    except ValueError:
        return None
    month_text = _text(node.find("Month"))
    day_text = _text(node.find("Day"))
    months = {
        "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
        "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
    }
    try:
        month = int(month_text) if month_text.isdigit() else months.get(month_text[:3], 1)
        day = int(day_text) if day_text.isdigit() else 1
        return date(year, month, day)
    except ValueError:
        return date(year, 1, 1)
