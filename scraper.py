"""Backward-compatible entry point for the HuGE score scraper."""

from huge_rag.scraping import fetch_result, main

__all__ = ["fetch_result", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
