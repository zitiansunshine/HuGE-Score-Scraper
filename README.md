# Tissue-Specific PPI Analysis with Trait-Specific Human Genetic Evidence

The platform connects tissue-specific HumanBase protein-protein interaction (PPI) networks with trait-specific Human Genetic Evidence scores (HuGE). A user can retrieve exact HuGE scores, test
PPI enrichment, rank genes by threshold-passing network edges, and evaluate whether each selected interaction is supported by eligible papers. The user supplies the genes, traits, tissue, HumanBase
network, background gene set, and confidence threshold.

Deterministic code calculates score categories, edge counts, hypergeometric p-values, fold enrichment, and gene rankings.

Hybrid retrieval-augmented generation (RAG) is used for evidence interpretation. It combines Cardiometabolic Disease Knowledge Portal (CMDKP) context with eligible PubMed papers. Local MedCPT models retrieve and rerank evidence for the gene-trait pairs and selected PPI edges. LangChain then retrieves literature evidence for the highest-ranked protein pairs that pass the user-defined confidence threshold. An Anthropic API or another OpenAI-compatible LLM endpoint then produces one cited research summary. The LLM does not calculate or change HuGE scores or PPI statistics.

Pull the image with:

```bash
docker pull zitiansunshine/huge-scraper:latest
```

> **Research use only.** This software is not intended for clinical diagnosis, treatment selection,
> or other clinical decision support.

## Architecture

- The Playwright scraper exports TSV, JSONL, or optional Parquet observations.
- PostgreSQL/pgvector stores score history, normalized entities, documents, chunks, and vectors.
- `ncbi/MedCPT-Query-Encoder`, `ncbi/MedCPT-Article-Encoder`, and
  `ncbi/MedCPT-Cross-Encoder` run locally.
- FastAPI exposes question, score, and evidence endpoints.
- Streamlit provides the researcher-facing interface.
- LangChain retrieves literature evidence for the highest-ranked protein pairs that pass the user-defined confidence threshold.
- Generation supports the native Anthropic Messages API and OpenAI-compatible chat completions.

## Pipeline workflow

The user supplies one or more comma-separated genes and one or more comma-separated traits. The
pipeline evaluates every gene-trait combination.

1. It retrieves all requested HuGE scores first and writes one TSV score file per pair.
2. When a HumanBase network is supplied, deterministic code filters the background, tests PPI
   enrichment, and ranks the input genes by threshold-passing edges.
3. The RAG stage retrieves eligible PubMed papers for every gene-trait pair and selected PPI edge.
   It also retrieves supplemental CMDKP context.
4. Local MedCPT models embed, retrieve, and rerank the evidence.
5. The configured LLM receives the fixed score table, fixed PPI results, and retrieved evidence.
6. It returns one cited analysis with paper links, access dates, warnings, and retrieval provenance.
   It distinguishes predicted functional interactions from proven physical protein binding.

Use `--score-only` when only the HuGE scores and TSV files are required. Omit `--score-only` to run
the complete retrieval-augmented generation workflow.

## Scraper interfaces

Run a single gene-trait query:

```bash
python scraper.py SLC30A8 T2D
```

It prints `gene<TAB>phenotype<TAB>score`. Errors retain the `ERROR:` prefix. Batch mode reuses one
browser and accepts a two-column, tab-separated file:

```bash
python scraper.py \
  --batch gene_phenotype_pairs.tsv \
  --output data/scores.jsonl \
  --format jsonl \
  --concurrency 4
```

Parquet output is supported when `pandas` and `pyarrow` are installed. Extraction failures save
HTML and screenshots under `diagnostics/`. The `sample_script_on_hpc.sh` file provides resource,
trait, and array-job parameters for HPC execution.

## Local setup

### Get the source

Clone the repository and enter its root directory:

```bash
git clone https://github.com/zitiansunshine/HuGE-Score-Scraper.git
cd HuGE-Score-Scraper
```

The source repository and the Docker Hub image are released separately. Build from the checked-out
source when you need the pipeline version documented in this README.

### Build the Docker image first

Build both Intel/AMD and Apple Silicon variants without pushing them. Run this command from the
repository root:

```bash
docker buildx build \
  --pull \
  --no-cache \
  --platform linux/amd64,linux/arm64 \
  -t zitiansunshine/huge-scraper:latest \
  .
```

This leaves both results in the Buildx cache and does not push them. Before a local Compose run,
load the current platform into the Docker image store. Use `linux/arm64` on Apple Silicon or
`linux/amd64` on an Intel/AMD host:

```bash
docker buildx build \
  --pull \
  --platform linux/arm64 \
  -t zitiansunshine/huge-scraper:latest \
  --load \
  .
```

After local testing, publish both platforms as one Docker Hub image:

```bash
docker login

docker buildx build \
  --platform linux/amd64,linux/arm64 \
  -t zitiansunshine/huge-scraper:latest \
  --push \
  .
```

Do not add `--load` to the multi-platform push command. Confirm the published platforms with:

```bash
docker buildx imagetools inspect zitiansunshine/huge-scraper:latest
```

### One-command workflow

After the one-time `.env` setup below, select one of three modes.

To extract only the HuGE score, add `--score-only`:

```bash
docker compose run --rm pipeline SLC30A8 T2D --score-only
```

Score-only mode applies database migrations, scrapes and stores the exact score with provenance,
and prints the result. It does not query PubMed, retrieve CMDKP evidence, download MedCPT models,
or call an LLM. Therefore, it does not require a working LLM API token.

For multiple genes and traits, provide comma-separated values. The application evaluates the
Cartesian product. This example retrieves four scores:

```bash
docker compose run --rm pipeline "SLC30A8,PPARG" "T2D,BMI" --score-only
```

The four combinations are `SLC30A8/T2D`, `SLC30A8/BMI`, `PPARG/T2D`, and `PPARG/BMI`.
Each combination also produces a one-line TSV file. The default files are:

```text
data/score_files/SLC30A8_T2D_gene.txt
data/score_files/SLC30A8_BMI_gene.txt
data/score_files/PPARG_T2D_gene.txt
data/score_files/PPARG_BMI_gene.txt
```

A successful file contains `gene<TAB>trait<TAB>score`. A null, timed-out, or failed score uses an
`ERROR:` value. The Docker volume makes these files available on the host. Both score-only
and full RAG mode write them because score extraction always runs first. Use
`--score-output-dir data/another_directory` to select another directory under the mounted `data/`
folder.

If the score files are already available, use `--scores-dir` to skip HuGE scraping and run the remaining
RAG stages:

```bash
docker compose run --rm pipeline \
  "SLC30A8,PPARG" \
  "T2D,BMI" \
  --scores-dir data/score_files
```

This mode reads the same `<gene>_<trait>_gene.txt` files that the Docker scraper creates. It loads
one file for every requested gene-trait combination before PubMed, CMDKP, MedCPT, and LLM
analysis. It does not start Playwright or contact the HuGE calculator. An `ERROR:` value or a
missing pair file becomes `NOT AVAILABLE`, and the LLM must report that no HuGE score is
available. Keep the input directory under `data/` so the Docker Compose data mount makes it
available inside the container.

To run the full RAG pipeline, omit `--score-only`:

```bash
docker compose run --rm pipeline SLC30A8 T2D
```

For a full multi-pair analysis, omit `--score-only`:

```bash
docker compose run --rm pipeline "SLC30A8,PPARG" "T2D,BMI"
```

### HumanBase PPI enrichment analysis

Place a HumanBase tissue-network CSV or TSV file under `data/`. The Docker Compose service mounts
that directory at `/app/data`, so a host file at `./data/networks/adipose.csv` is supplied as
`data/networks/adipose.csv`.

The file can use the columns `protein1`, `protein2`, and `confidence`. The pipeline also accepts any
header names when the first three columns contain the two gene symbols and confidence value.

Run the score-first RAG pipeline and add the network inputs:

```bash
docker compose run --rm pipeline \
  "PPARG,ADIPOQ" \
  "BMI" \
  --ppi-network-path data/networks/adipose.csv \
  --ppi-tissue adipose \
  --ppi-confidence-threshold 0.17 \
  --ppi-background-genes-path data/networks/background_genes.txt
```

Files outside the repository can be mounted read-only. This complete example retrieves fresh
scores for eight gene-trait combinations and runs the adipose HumanBase analysis:

```bash
docker compose run --rm \
  -v "$HOME/Downloads/adipose_tissue_gene_symbol.csv:/app/data/adipose_tissue_gene_symbol.csv:ro" \
  -v "$HOME/Downloads/RYSA_KOBS_allpeople_allcells_10%_NGLung_expressed_genes_allchr_shared_expressed_genes.txt:/app/data/background_genes.txt:ro" \
  pipeline \
  "SLC30A8,PPARG,ADIPOQ,ITIH5" \
  "T2D,BMI" \
  --ppi-network-path data/adipose_tissue_gene_symbol.csv \
  --ppi-tissue adipose \
  --ppi-confidence-threshold 0.17 \
  --ppi-background-genes-path data/background_genes.txt
```

The command omits `--scores-dir`, so it retrieves every HuGE score again before the RAG and PPI
stages.

The threshold defaults to `0.17`. An edge passes only when its confidence is strictly greater than
the threshold. Use `--ppi-max-edges 20` to control how many top passing edges receive pair-level
PubMed retrieval. This cap does not change `k`, the complete passing-edge table, or the gene
ranking.

The background gene-list path is required. `M` is the number of network edges with both genes in
the background. `K` is the number of those edges above the threshold. `n` is the number of
background edges with both genes in the input set. `k` is the number of those input edges above
the threshold. The p-value is
`scipy.stats.hypergeom.sf(k - 1, M, K, n)`. Fold enrichment is `(k / n) / (K / M)`.
The gene ranking includes every input gene, including genes with zero passing edges.

The program calculates the edge counts, hypergeometric p-value, fold enrichment, and gene ranking
with deterministic code. LangChain coordinates the pair-level paper searches. MedCPT retrieves and
reranks those papers. The LLM interprets the supplied results but cannot change the statistics.
HumanBase edges are predicted tissue-specific functional interactions. They are not treated as
proof of direct physical protein binding.

If an input gene is absent from the supplied background gene set, the program does not treat its
zero edge count as a negative interaction result. It reports the actual gene symbol separately.
For example:

```text
SLC30A8 was not evaluable in the background-filtered test.
```

The full workflow completes every score request first. It then performs PubMed ingestion and
hybrid retrieval separately for every combination. Finally, it sends the complete score table and
the deduplicated pair-level evidence to the LLM for one combined cited analysis.

Every requested combination remains in that score table. If scraping returns a null score, a
timeout error, or another non-success status, the LLM receives `NOT AVAILABLE` and must state that
no HuGE score is available. Missing scores do not receive an evidence-strength category.

Valid scores receive one deterministic category before they reach the LLM:

- Compelling: `score ≥ 350`
- Extreme: `100 ≤ score < 350`
- Very Strong: `30 ≤ score < 100`
- Strong: `10 ≤ score < 30`
- Moderate: `3 ≤ score < 10`
- Anecdotal: `1 < score < 3`
- No Evidence: `score ≤ 1`

The prompt requires the LLM to use the supplied category without recalculating it.

This single run command starts PostgreSQL when necessary, applies migrations, scrapes the HuGE score,
retrieves eligible PubMed papers, retrieves supplemental CMDKP context, builds the MedCPT index,
and prints the cited answer. The Docker image must be built or pulled first as shown above. The first
full run downloads the MedCPT models, so it takes longer. Later runs reuse the image, database, and
model cache:

```bash
docker compose run --rm pipeline SLC30A8 T2D
```

Later score-only runs use the same image:

```bash
docker compose run --rm pipeline SLC30A8 T2D --score-only
```

If the trait code is not a useful PubMed search term, an optional descriptive name improves the
paper search without changing the required gene and trait arguments:

```bash
docker compose run --rm pipeline SLC30A8 T2D --trait-name "type 2 diabetes"
```

Use `--json` when the complete machine-readable response is required.

The web interface provides the same workflow. Start it once with `docker compose up -d api ui`,
open `http://localhost:8501`, enter the gene and trait, and select **Run analysis**. The interface
calls `POST /api/v1/run` and completes the full pipeline before it displays the result.

### One-time environment setup

1. Create a local `.env` file manually. This repository deliberately does not include `.env`,
`.env.example`, or another environment-file template. For Anthropic, add:

```dotenv
LLM_PROVIDER=anthropic
LLM_BASE_URL=https://api.anthropic.com/v1
LLM_API_KEY=your-anthropic-api-key
LLM_MODEL=claude-sonnet-5
LLM_MAX_TOKENS=16384
ANTHROPIC_API_VERSION=2023-06-01
NCBI_EMAIL=your-email@example.org
```

Use a model ID available to your Anthropic account. `claude-sonnet-5` is a balanced default when
that model is available. Keep the API key only in `.env`. All `.env*` files are excluded from Git
and from the Docker build context.

Do not place a real API key, token identifier, account identifier, or email address in a source
file, Compose file, Dockerfile, command-line argument, or Git commit. Before a commit, confirm that
the local environment file remains ignored:

```bash
git check-ignore .env
git status --short --ignored
```

The repository intentionally publishes no environment-file template. The examples in this README
contain placeholders only. Replace them only inside your untracked local `.env` file.

Score-only mode does not need an LLM token. Docker Compose still expects the local file, so an empty
file is sufficient:

```bash
touch .env
docker compose run --rm pipeline SLC30A8 T2D --score-only
```

The native client calls Anthropic `POST /v1/messages`. It supplies `x-api-key` and
`anthropic-version` headers and passes the grounding rules as the Messages API system prompt.

An OpenAI-compatible provider remains available with:

```dotenv
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=your-api-token
LLM_MODEL=your-model-name
```

To use Anthropic through its official OpenAI compatibility endpoint instead of the native
Messages client, use:

```dotenv
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.anthropic.com/v1
LLM_API_KEY=your-anthropic-api-key
LLM_MODEL=claude-sonnet-5
```

This configuration calls Anthropic `POST /v1/chat/completions`. If the compatibility layer causes
an unsupported-feature or response-format problem, change only `LLM_PROVIDER` to `anthropic` to
use the project's native Anthropic Messages client.

2. Start PostgreSQL and initialize the schema:

```bash
docker compose up -d postgres
docker compose run --rm migrate
```

3. Import score artifacts and ingest evidence:

```bash
docker compose run --rm api huge-rag import-scores data/scores.jsonl
docker compose run --rm api huge-rag ingest-pubmed SLC30A8 T2D \
  --phenotype-label "type 2 diabetes"
docker compose run --rm api huge-rag ingest-cmdkp SLC30A8 T2D
docker compose run --rm api huge-rag index
```

The first indexing and evidence query downloads the configured MedCPT models into the persistent
`model-cache` volume.

4. Start the API and interface:

```bash
docker compose up -d api ui
```

Open `http://localhost:8501`. API documentation is available at `http://localhost:8000/docs`.

## Interfaces

- `POST /api/v1/ask`: cited hybrid question answering
- `POST /api/v1/run`: complete scrape-to-answer workflow using only a gene and trait
- `GET /api/v1/scores`: exact scores with gene, phenotype, minimum, maximum, and limit filters
- `GET /api/v1/evidence`: hybrid lexical/vector evidence retrieval
- `GET /health`: database and service health

Example:

```bash
curl -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the HuGE score for SLC30A8 in T2D, and what evidence supports it?"}'
```

Administrative commands are exposed through `huge-rag --help`. Refreshes are manual in v1.
Indexing is incremental: unchanged source records are identified by stable IDs and content hashes.

## Tests and evaluation

Install development dependencies and run:

```bash
python -m pip install -r requirements-dev.txt
pytest
ruff check .
```

Tests use recorded PubMed fixtures and mock model responses; normal CI does not contact CMDKP,
PubMed, or a model API. `huge-rag evaluate benchmarks/curated_questions.json` validates the curated
benchmark scaffold. A PostgreSQL integration test runs only when `TEST_DATABASE_URL` is provided.
