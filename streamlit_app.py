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
run_ppi = st.checkbox("Add HumanBase tissue-network and literature analysis")
ppi_network_path = ""
ppi_tissue = ""
ppi_confidence_threshold = 0.17
ppi_background_genes_path = ""
ppi_max_edges = 20
if run_ppi:
    st.caption(
        "Place the network under the local data/ directory. "
        "Use its container path, such as data/networks/adipose.csv."
    )
    ppi_network_path = st.text_input(
        "HumanBase network path",
        placeholder="data/networks/adipose.csv",
    )
    ppi_tissue = st.text_input("Tissue", placeholder="adipose")
    ppi_confidence_threshold = st.number_input(
        "Confidence threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.17,
        step=0.01,
        help="An edge passes only when its confidence is greater than this value.",
    )
    ppi_background_genes_path = st.text_input(
        "Background gene-list path",
        placeholder="data/networks/background_genes.txt",
        help="Required to reproduce the notebook's population-edge filtering.",
    )
    ppi_max_edges = st.number_input(
        "Maximum edges for literature retrieval",
        min_value=1,
        max_value=100,
        value=20,
        step=1,
    )

if st.button(
    "Run analysis",
    type="primary",
    disabled=(
        not gene.strip()
        or not trait.strip()
        or (
            run_ppi
            and (
                not ppi_network_path.strip()
                or not ppi_tissue.strip()
                or not ppi_background_genes_path.strip()
            )
        )
    ),
):
    payload = {"gene": gene.strip(), "trait": trait.strip()}
    if run_ppi:
        payload.update(
            {
                "ppi_network_path": ppi_network_path.strip(),
                "ppi_tissue": ppi_tissue.strip(),
                "ppi_confidence_threshold": ppi_confidence_threshold,
                "ppi_background_genes_path": (
                    ppi_background_genes_path.strip() or None
                ),
                "ppi_max_edges": int(ppi_max_edges),
            }
        )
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
        if result.get("ppi_analysis"):
            st.subheader("HumanBase functional interaction analysis")
            st.json(result["ppi_analysis"])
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
                    "ppi_analysis": result.get("ppi_analysis"),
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
