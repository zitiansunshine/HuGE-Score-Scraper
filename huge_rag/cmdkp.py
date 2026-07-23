from __future__ import annotations

from datetime import UTC, datetime

from playwright.async_api import async_playwright

from huge_rag.documents import content_hash
from huge_rag.models import DocumentRecord
from huge_rag.normalization import normalize_gene, normalize_phenotype


async def fetch_cmdkp_evidence(
    gene: str,
    phenotype: str,
    *,
    timeout_ms: int = 120_000,
) -> list[DocumentRecord]:
    gene = normalize_gene(gene)
    phenotype = normalize_phenotype(phenotype)
    url = f"https://hugeamp.org/gene.html?gene={gene}"
    accessed_at = datetime.now(UTC)
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"],
        )
        try:
            page = await browser.new_page()
            await page.goto(url, wait_until="networkidle", timeout=timeout_ms)
            await page.get_by_text(gene, exact=True).first.wait_for(timeout=timeout_ms)
            sections = await page.evaluate(
                """
                () => Array.from(document.querySelectorAll('h1,h2,h3,h4')).map((heading, index) => {
                    let container = heading.closest(
                        'section, article, .card, .panel, .row'
                    ) || heading.parentElement;
                    let text = (container && container.innerText || '').trim();
                    return {index, heading: (heading.innerText || '').trim(), text};
                }).filter(item => item.heading && item.text.length > item.heading.length)
                """
            )
        finally:
            await browser.close()

    documents: list[DocumentRecord] = []
    seen_hashes: set[str] = set()
    for section in sections:
        heading = section["heading"]
        text = section["text"]
        digest = content_hash(text)
        if digest in seen_hashes or len(text) < 80:
            continue
        seen_hashes.add(digest)
        documents.append(
            DocumentRecord(
                source_id=f"cmdkp:{gene}:{section['index']}:{digest[:12]}",
                source_type="cmdkp",
                title=f"{gene}: {heading}",
                content=text,
                source_url=url,
                gene_symbol=gene,
                phenotype_code=phenotype,
                evidence_type=_evidence_type(heading),
                accessed_at=accessed_at,
                metadata={"section": heading},
                content_hash=digest,
            )
        )
    return documents


def _evidence_type(heading: str) -> str:
    lowered = heading.lower()
    mappings = {
        "huge": "huge_score_context",
        "common variant": "common_variant_association",
        "rare variant": "rare_variant_association",
        "colocal": "colocalization",
        "expression": "gene_expression",
        "effector": "predicted_effector_gene",
    }
    return next((value for key, value in mappings.items() if key in lowered), "portal_section")
