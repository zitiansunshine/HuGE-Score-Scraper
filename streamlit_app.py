import os

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="HuGE Score Research Assistant", layout="wide")
st.title("HuGE Score Research Assistant")
st.caption("Research use only — not for clinical diagnosis or treatment decisions.")

with st.sidebar:
    st.header("Connection")
    st.caption(f"API: {API_BASE_URL}")

st.subheader("Run a complete gene–trait analysis")
st.write(
    "Enter one or more comma-separated genes and traits. "
    "The application evaluates every gene–trait combination."
)
gene = st.text_input("Gene symbol(s)", placeholder="e.g. SLC30A8, PPARG")
trait = st.text_input("Trait code(s)", placeholder="e.g. T2D, BMI")

if st.button(
    "Run analysis",
    type="primary",
    disabled=not gene.strip() or not trait.strip(),
):
    payload = {"gene": gene.strip(), "trait": trait.strip()}
    try:
        with st.spinner(
            "Scraping the score, retrieving papers, indexing evidence, and writing the answer..."
        ):
            response = httpx.post(
                f"{API_BASE_URL}/api/v1/run",
                json=payload,
                timeout=1_800,
            )
            response.raise_for_status()
            result = response.json()
    except httpx.HTTPError as exc:
        st.error(f"Request failed: {exc}")
    else:
        st.subheader("Answer")
        st.markdown(result["answer"])
        if result.get("warnings"):
            for warning in result["warnings"]:
                st.warning(warning)
        if result.get("scores"):
            st.subheader("Exact HuGE scores")
            st.dataframe(result["scores"], use_container_width=True, hide_index=True)
        st.subheader("Sources")
        for citation in result.get("citations", []):
            status = " — preprint result" if citation.get("is_preprint") else ""
            st.markdown(
                f"**[{citation['citation_id']}] {citation['title']}{status}**  \n"
                f"Journal: {citation.get('journal') or 'Not supplied'}  \n"
                f"[Paper link]({citation.get('paper_url') or citation['source_url']})"
            )
            if citation.get("pubmed_url"):
                st.markdown(f"[PubMed record]({citation['pubmed_url']})")
            if citation.get("doi"):
                st.caption(f"DOI: {citation['doi']}")
        with st.expander("Retrieved evidence and audit details"):
            st.json(
                {
                    "request_id": result["request_id"],
                    "query_type": result["query_type"],
                    "resolved_genes": result["resolved_genes"],
                    "resolved_phenotypes": result["resolved_phenotypes"],
                    "data_access_date": result.get("data_access_date"),
                    "reproducibility": result["reproducibility"],
                    "evidence": result["evidence"],
                }
            )

with st.expander("Advanced: ask a question about data that is already indexed"):
    question = st.text_area(
        "Research question",
        placeholder="Which genes have the strongest HuGE evidence for T2D?",
        height=100,
    )
    if st.button("Ask indexed data", disabled=not question.strip()):
        try:
            response = httpx.post(
                f"{API_BASE_URL}/api/v1/ask",
                json={"question": question},
                timeout=180,
            )
            response.raise_for_status()
            st.json(response.json())
        except httpx.HTTPError as exc:
            st.error(f"Request failed: {exc}")
