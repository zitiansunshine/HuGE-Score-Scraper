from __future__ import annotations

from dataclasses import dataclass

DISALLOWED_DOI_PREFIXES = ("10.3390/", "10.3389/")
DISALLOWED_JOURNAL_TERMS = ("frontiers in ", "frontiers of ")
DISALLOWED_PUBLISHER_TERMS = ("mdpi", "frontiers media", "frontiers research foundation")
NON_PAPER_PUBLICATION_TYPES = {
    "abstract",
    "comment",
    "congress",
    "editorial",
    "letter",
    "news",
    "newspaper article",
    "published erratum",
    "retracted publication",
    "retraction of publication",
}

PREPRINT_TERMS = ("biorxiv", "medrxiv", "research square", "arxiv")


@dataclass(frozen=True)
class PublicationDecision:
    eligible: bool
    reason: str | None
    paper_url: str | None
    is_preprint: bool
    journal_priority: int


def evaluate_publication(
    *,
    doi: str | None,
    pmcid: str | None,
    journal: str,
    publisher: str,
    publication_types: list[str],
) -> PublicationDecision:
    normalized_doi = (doi or "").strip().lower()
    normalized_journal = journal.strip().lower()
    normalized_publisher = publisher.strip().lower()
    normalized_types = {value.strip().lower() for value in publication_types}

    is_preprint = "preprint" in normalized_types or any(
        term in normalized_journal for term in PREPRINT_TERMS
    )
    paper_url = _paper_url(doi=normalized_doi or None, pmcid=pmcid)
    priority = journal_priority(journal)

    if not paper_url:
        return PublicationDecision(False, "missing_paper_link", None, is_preprint, priority)
    if normalized_doi.startswith(DISALLOWED_DOI_PREFIXES):
        return PublicationDecision(
            False,
            "excluded_publisher_doi",
            paper_url,
            is_preprint,
            priority,
        )
    if normalized_journal.startswith("frontiers") or any(
        term in normalized_journal for term in DISALLOWED_JOURNAL_TERMS
    ):
        return PublicationDecision(False, "excluded_journal", paper_url, is_preprint, priority)
    if any(term in normalized_publisher for term in DISALLOWED_PUBLISHER_TERMS):
        return PublicationDecision(False, "excluded_publisher", paper_url, is_preprint, priority)
    if normalized_types & NON_PAPER_PUBLICATION_TYPES or any(
        "abstract" in publication_type for publication_type in normalized_types
    ):
        return PublicationDecision(False, "not_a_research_paper", paper_url, is_preprint, priority)
    return PublicationDecision(True, None, paper_url, is_preprint, priority)


def journal_priority(journal: str) -> int:
    normalized = " ".join(journal.casefold().split())
    preferred = (
        normalized.startswith("nature"),
        normalized == "science" or normalized.startswith("science "),
        normalized == "cell" or normalized.startswith("cell ") or normalized.endswith(" cell"),
        normalized.startswith("proceedings of the national academy of sciences"),
        normalized == "pnas" or normalized.startswith("pnas "),
        normalized.startswith("nucleic acids research"),
        normalized.startswith("genome biology"),
        normalized.startswith("genome medicine"),
        "american journal of human genetics" in normalized,
        normalized == "ajhg" or normalized.startswith("ajhg "),
    )
    return 2 if any(preferred) else 0


def _paper_url(*, doi: str | None, pmcid: str | None) -> str | None:
    if pmcid:
        normalized_pmcid = pmcid.strip().upper()
        return f"https://www.ncbi.nlm.nih.gov/pmc/articles/{normalized_pmcid}/"
    if doi:
        return f"https://doi.org/{doi}"
    return None
