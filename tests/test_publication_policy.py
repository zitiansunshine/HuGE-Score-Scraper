from huge_rag.publication_policy import evaluate_publication, journal_priority


def test_excludes_mdpi_and_frontiers_doi_prefixes():
    mdpi = evaluate_publication(
        doi="10.3390/genes10100001",
        pmcid=None,
        journal="Genes",
        publisher="",
        publication_types=["Journal Article"],
    )
    frontiers = evaluate_publication(
        doi="10.3389/fgene.2024.1",
        pmcid=None,
        journal="Frontiers in Genetics",
        publisher="Frontiers Media",
        publication_types=["Journal Article"],
    )
    assert mdpi.eligible is False
    assert frontiers.eligible is False


def test_requires_a_paper_link_and_rejects_non_paper_material():
    no_link = evaluate_publication(
        doi=None,
        pmcid=None,
        journal="Genome Biology",
        publisher="",
        publication_types=["Journal Article"],
    )
    editorial = evaluate_publication(
        doi="10.1000/editorial",
        pmcid=None,
        journal="Genome Biology",
        publisher="",
        publication_types=["Editorial"],
    )
    meeting_abstract = evaluate_publication(
        doi="10.1000/meeting-abstract",
        pmcid=None,
        journal="Genome Biology",
        publisher="",
        publication_types=["Meeting Abstract"],
    )
    assert no_link.reason == "missing_paper_link"
    assert editorial.reason == "not_a_research_paper"
    assert meeting_abstract.reason == "not_a_research_paper"


def test_marks_preprints_and_prioritizes_requested_journal_families():
    preprint = evaluate_publication(
        doi="10.1101/2026.01.01.123456",
        pmcid=None,
        journal="medRxiv",
        publisher="Cold Spring Harbor Laboratory",
        publication_types=["Preprint"],
    )
    assert preprint.eligible is True
    assert preprint.is_preprint is True
    assert journal_priority("Nature Genetics") == 2
    assert journal_priority("Genome Medicine") == 2
    assert journal_priority("The American Journal of Human Genetics") == 2
    assert journal_priority("An unrelated journal") == 0
    assert journal_priority("Social Science & Medicine") == 0
