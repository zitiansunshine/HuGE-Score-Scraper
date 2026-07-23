from __future__ import annotations

import argparse
import asyncio
import os
import re
import subprocess
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from playwright.async_api import Browser, Page, Playwright, async_playwright

from huge_rag.models import ScrapeResult, ScrapeStatus
from huge_rag.normalization import normalize_gene, normalize_phenotype

PRIMARY_RESULT_SELECTOR = "div.col-md-6[style='text-align: right; white-space: nowrap;']"
FALLBACK_RESULT_SELECTOR = "div.col-md-6[style='text-align: right;']"
SCORE_RE = re.compile(r"(?<![\d.,])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\d.,])")
LABELED_SCORE_RE = re.compile(
    r"\bHuGE\s+Score\s*:?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\b",
    re.I,
)
EQUATION_RESULT_RE = re.compile(
    r"=\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*$",
)
UNAVAILABLE_RESULT_RE = re.compile(
    r"\b(?:error|failed|failure|null|not available|no (?:huge )?score|time(?:d)?\s*out|timeout)\b",
    re.I,
)


class ScoreUnavailableError(ValueError):
    pass


def parse_score(text: str) -> float:
    stripped = text.strip()
    if UNAVAILABLE_RESULT_RE.search(stripped):
        raise ScoreUnavailableError(f"Portal did not return a HuGE score: {text}")
    match = (
        LABELED_SCORE_RE.search(stripped)
        or EQUATION_RESULT_RE.search(stripped)
        or SCORE_RE.search(stripped)
    )
    if not match:
        raise ValueError(f"No numeric score found in: {text}")
    score = float(match.group(1).replace(",", ""))
    if score < 0 or score > 1_000_000:
        raise ValueError(f"Score outside accepted range: {score}")
    return score


def scraper_version() -> str:
    env_version = os.getenv("SCRAPER_VERSION")
    if env_version:
        return env_version
    with suppress(Exception):
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    return "unknown"


class HuGEScraper:
    def __init__(
        self,
        *,
        timeout_ms: int = 120_000,
        settle_ms: int = 20_000,
        retries: int = 3,
        concurrency: int = 4,
        diagnostics_dir: Path = Path("diagnostics"),
    ) -> None:
        self.timeout_ms = timeout_ms
        self.settle_ms = settle_ms
        self.retries = retries
        self.semaphore = asyncio.Semaphore(concurrency)
        self.diagnostics_dir = diagnostics_dir
        self.playwright: Playwright | None = None
        self.browser: Browser | None = None

    async def __aenter__(self) -> HuGEScraper:
        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"],
        )
        return self

    async def __aexit__(self, *_: Any) -> None:
        if self.browser:
            await self.browser.close()
        if self.playwright:
            await self.playwright.stop()

    async def fetch(self, gene: str, phenotype: str) -> ScrapeResult:
        accessed_at = datetime.now(UTC)
        try:
            normalized_gene = normalize_gene(gene)
            normalized_phenotype = normalize_phenotype(phenotype)
        except ValueError as exc:
            return ScrapeResult(
                gene_symbol=gene.strip().upper(),
                phenotype_code=phenotype.strip(),
                source_url="https://hugeamp.org/hugecalculator.html",
                accessed_at=accessed_at,
                scraper_version=scraper_version(),
                status=ScrapeStatus.INVALID_INPUT,
                error=str(exc),
            )

        url = (
            "https://hugeamp.org/hugecalculator.html"
            f"?gene={normalized_gene}&phenotype={normalized_phenotype}"
        )
        last_error: Exception | None = None
        diagnostic_html: str | None = None
        diagnostic_screenshot: str | None = None
        for attempt in range(1, self.retries + 1):
            page: Page | None = None
            try:
                async with self.semaphore:
                    if not self.browser:
                        raise RuntimeError("HuGEScraper must be used as an async context manager")
                    page = await self.browser.new_page()
                    raw_text, score = await self._fetch_original_result(
                        page,
                        url,
                        normalized_gene,
                    )
                    return ScrapeResult(
                        gene_symbol=normalized_gene,
                        phenotype_code=normalized_phenotype,
                        score=score,
                        source_url=url,
                        accessed_at=accessed_at,
                        scraper_version=scraper_version(),
                        raw_text=raw_text,
                        status=ScrapeStatus.SUCCESS,
                        attempts=attempt,
                    )
            except Exception as exc:
                last_error = exc
                if page:
                    diagnostic_html, diagnostic_screenshot = await self._save_diagnostics(
                        page, normalized_gene, normalized_phenotype, attempt
                    )
                if attempt < self.retries:
                    await asyncio.sleep(min(2 ** (attempt - 1), 8))
            finally:
                if page:
                    await page.close()

        return ScrapeResult(
            gene_symbol=normalized_gene,
            phenotype_code=normalized_phenotype,
            source_url=url,
            accessed_at=accessed_at,
            scraper_version=scraper_version(),
            status=ScrapeStatus.EXTRACTION_ERROR,
            error=str(last_error) if last_error else "Unknown extraction error",
            attempts=self.retries,
            diagnostic_html=diagnostic_html,
            diagnostic_screenshot=diagnostic_screenshot,
        )

    async def fetch_many(self, pairs: list[tuple[str, str]]) -> list[ScrapeResult]:
        return await asyncio.gather(*(self.fetch(gene, phenotype) for gene, phenotype in pairs))

    async def _fetch_original_result(
        self,
        page: Page,
        url: str,
        gene: str,
    ) -> tuple[str, float]:
        """Use the original repository's proven portal synchronization sequence."""
        await page.goto(url, timeout=self.timeout_ms)
        await page.wait_for_selector(
            f"text='{gene}'",
            timeout=min(self.timeout_ms, 90_000),
        )
        try:
            result_element = await page.wait_for_selector(
                PRIMARY_RESULT_SELECTOR,
                timeout=min(self.timeout_ms, 90_000),
            )
        except Exception:
            result_element = await page.wait_for_selector(
                FALLBACK_RESULT_SELECTOR,
                timeout=min(self.timeout_ms, 90_000),
            )
        if result_element is None:
            raise ValueError("HuGE result element was not found")
        await page.wait_for_timeout(self.settle_ms)
        raw_text = (await result_element.text_content() or "").strip()
        return raw_text, parse_score(raw_text)

    async def _save_diagnostics(
        self, page: Page, gene: str, phenotype: str, attempt: int
    ) -> tuple[str | None, str | None]:
        self.diagnostics_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{gene}_{phenotype}_attempt{attempt}_{int(datetime.now().timestamp())}"
        html_path = self.diagnostics_dir / f"{stem}.html"
        screenshot_path = self.diagnostics_dir / f"{stem}.png"
        try:
            html_path.write_text(await page.content(), encoding="utf-8")
        except Exception:
            html_path = None
        try:
            await page.screenshot(path=str(screenshot_path), full_page=True)
        except Exception:
            screenshot_path = None
        return (
            str(html_path) if html_path else None,
            str(screenshot_path) if screenshot_path else None,
        )


async def fetch_result(gene: str, phenotype: str) -> str:
    """Backward-compatible single-pair interface returning a score or ERROR string."""
    async with HuGEScraper(concurrency=1) as scraper:
        result = await scraper.fetch(gene, phenotype)
    return str(result.score) if result.status == ScrapeStatus.SUCCESS else f"ERROR: {result.error}"


def _load_pairs(path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 2:
            raise ValueError(f"{path}:{line_number}: expected gene<TAB>phenotype")
        pairs.append((fields[0], fields[1]))
    return pairs


async def _run_batch(args: argparse.Namespace) -> int:
    pairs = _load_pairs(args.batch)
    async with HuGEScraper(
        timeout_ms=args.timeout_ms,
        retries=args.retries,
        concurrency=args.concurrency,
        diagnostics_dir=args.diagnostics_dir,
    ) as scraper:
        results = await scraper.fetch_many(pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "jsonl":
        with args.output.open("w", encoding="utf-8") as output:
            for result in results:
                output.write(result.model_dump_json() + "\n")
    else:
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("Parquet output requires pandas and pyarrow") from exc
        pd.DataFrame([result.model_dump(mode="json") for result in results]).to_parquet(
            args.output, index=False
        )
    failures = sum(result.status != ScrapeStatus.SUCCESS for result in results)
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch HuGE scores")
    parser.add_argument("gene", nargs="?")
    parser.add_argument("phenotype", nargs="?")
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--format", choices=("jsonl", "parquet"), default="jsonl")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout-ms", type=int, default=120_000)
    parser.add_argument("--diagnostics-dir", type=Path, default=Path("diagnostics"))
    args = parser.parse_args(argv)
    if args.batch:
        if not args.output:
            parser.error("--output is required with --batch")
        return asyncio.run(_run_batch(args))
    if not args.gene or not args.phenotype:
        parser.error("provide <gene> <phenotype> or --batch")
    result = asyncio.run(fetch_result(args.gene, args.phenotype))
    print(f"{args.gene}\t{args.phenotype}\t{result}")
    return 1 if result.startswith("ERROR:") else 0
