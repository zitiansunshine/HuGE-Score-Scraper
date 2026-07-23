import pytest

from huge_rag.normalization import normalize_gene, normalize_phenotype
from huge_rag.scraping import (
    FALLBACK_RESULT_SELECTOR,
    PRIMARY_RESULT_SELECTOR,
    HuGEScraper,
    parse_score,
)


def test_parse_score_accepts_integer_and_decimal():
    assert parse_score("HuGE score: 42.7") == 42.7
    assert parse_score("Score 0") == 0
    assert parse_score("HuGE score: 1,234.5") == 1234.5


def test_parse_score_uses_combined_result_in_portal_equation():
    portal_text = "360(Common variation BF) * 348(Rare variation BF) = 125280"

    assert parse_score(portal_text) == 125280


def test_parse_score_rejects_missing_or_unreasonable_value():
    with pytest.raises(ValueError, match="did not return a HuGE score"):
        parse_score("not available")
    with pytest.raises(ValueError, match="outside accepted range"):
        parse_score("1000001")


@pytest.mark.parametrize(
    "text",
    [
        "Expected timed out than 30,000 milliseconds",
        "Timeout 30000ms exceeded",
        "HuGE score is NULL",
        "No HuGE score is available",
        "ERROR: portal request failed after 3 attempts",
    ],
)
def test_parse_score_never_extracts_numbers_from_unavailable_results(text):
    with pytest.raises(ValueError, match="did not return a HuGE score"):
        parse_score(text)


def test_entity_input_validation():
    assert normalize_gene(" slc30a8 ") == "SLC30A8"
    assert normalize_phenotype("T2D") == "T2D"
    with pytest.raises(ValueError):
        normalize_gene("SLC30A8<script>")


class _FakeResultElement:
    async def text_content(self):
        return "360(Common variation BF) * 348(Rare variation BF) = 125280"


class _OriginalSequencePage:
    def __init__(self):
        self.calls = []

    async def goto(self, url, *, timeout):
        self.calls.append(("goto", url, timeout))

    async def wait_for_selector(self, selector, *, timeout):
        self.calls.append(("wait_for_selector", selector, timeout))
        return _FakeResultElement()

    async def wait_for_timeout(self, timeout):
        self.calls.append(("wait_for_timeout", timeout))


@pytest.mark.asyncio
async def test_original_github_scraper_sequence_is_preserved():
    page = _OriginalSequencePage()
    scraper = HuGEScraper(settle_ms=20_000)

    raw_text, score = await scraper._fetch_original_result(
        page,
        "https://hugeamp.org/example",
        "SLC30A8",
    )

    assert raw_text.endswith("= 125280")
    assert score == 125280
    assert page.calls == [
        ("goto", "https://hugeamp.org/example", 120_000),
        ("wait_for_selector", "text='SLC30A8'", 90_000),
        ("wait_for_selector", PRIMARY_RESULT_SELECTOR, 90_000),
        ("wait_for_timeout", 20_000),
    ]


class _FallbackSequencePage(_OriginalSequencePage):
    async def wait_for_selector(self, selector, *, timeout):
        self.calls.append(("wait_for_selector", selector, timeout))
        if selector == PRIMARY_RESULT_SELECTOR:
            raise TimeoutError("primary result was not found")
        return _FakeResultElement()


@pytest.mark.asyncio
async def test_original_github_scraper_fallback_is_preserved():
    page = _FallbackSequencePage()
    scraper = HuGEScraper(settle_ms=20_000)

    _, score = await scraper._fetch_original_result(
        page,
        "https://hugeamp.org/example",
        "SLC30A8",
    )

    assert score == 125280
    assert ("wait_for_selector", FALLBACK_RESULT_SELECTOR, 90_000) in page.calls
