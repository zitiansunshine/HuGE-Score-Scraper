import re

GENE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
PHENOTYPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


def normalize_gene(value: str) -> str:
    gene = value.strip().upper()
    if not GENE_RE.fullmatch(gene):
        raise ValueError(f"Invalid gene symbol: {value!r}")
    return gene


def normalize_phenotype(value: str) -> str:
    phenotype = value.strip()
    if not PHENOTYPE_RE.fullmatch(phenotype):
        raise ValueError(f"Invalid phenotype code: {value!r}")
    return phenotype


def normalized_terms(value: str, aliases: list[str] | None = None) -> list[str]:
    values = [value, *(aliases or [])]
    return list(dict.fromkeys(item.strip() for item in values if item.strip()))


def term_in_text(term: str, text: str) -> bool:
    return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", text, re.I))

