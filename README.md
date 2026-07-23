# HuGE Score Hybrid-RAG Research Platform

This repository extends the original Docker-based HuGE score scraper into a provenance-aware
research application. It combines exact Human Genetic Evidence scores from the Common Metabolic
Diseases Knowledge Portal with CMDKP sections and PubMed abstracts. Scores are queried
deterministically from PostgreSQL; MedCPT retrieves and reranks explanatory evidence; an
Anthropic Messages API or OpenAI-compatible endpoint produces cited answers.

> **Research use only.** This software is not intended for clinical diagnosis, treatment selection,
> or other clinical decision support.

## Architecture

- The Playwright scraper exports legacy TSV, JSONL, or optional Parquet observations.
- PostgreSQL/pgvector stores score history, normalized entities, documents, chunks, and vectors.
- `ncbi/MedCPT-Query-Encoder`, `ncbi/MedCPT-Article-Encoder`, and
  `ncbi/MedCPT-Cross-Encoder` run locally.
- FastAPI exposes question, score, and evidence endpoints.
- Streamlit provides the researcher-facing interface.
- Generation supports the native Anthropic Messages API and OpenAI-compatible chat completions.

## Pipeline workflow

The user supplies one or more comma-separated genes and one or more comma-separated traits. The
pipeline evaluates every gene-trait combination.

1. It retrieves all requested HuGE scores first and writes one legacy TSV score file per pair.
2. In full mode, it retrieves eligible PubMed papers for each pair and supplemental CMDKP context.
3. It uses local MedCPT models to embed, retrieve, and rerank the evidence.
4. It sends the complete score table and selected paper evidence to the configured LLM.
5. It returns one grounded analysis with exact scores, deterministic strength categories, detailed
   paper links, access dates, warnings, and retrieval provenance.

Use `--score-only` when only the HuGE scores and TSV files are required. Omit `--score-only` to run
the complete retrieval-augmented generation workflow.

## Backward-compatible scraper

The original interface is unchanged:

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
HTML and screenshots under `diagnostics/`. The existing `sample_script_on_hpc.sh` resource, trait,
and array-job parameters have not been changed.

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
  --platform linux/amd64,linux/arm64 \
  -t zitiansunshine/huge-scraper \
  .
```

This leaves both results in the Buildx cache and does not push them. Before a local Compose run,
load the current platform into the Docker image store. Use `linux/arm64` on Apple Silicon or
`linux/amd64` on an Intel/AMD host:

```bash
docker buildx build \
  --platform linux/arm64 \
  -t zitiansunshine/huge-scraper \
  --load \
  .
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
Each combination also produces a backward-compatible, one-line TSV file. The default files are:

```text
data/score_files/SLC30A8_T2D_gene.txt
data/score_files/SLC30A8_BMI_gene.txt
data/score_files/PPARG_T2D_gene.txt
data/score_files/PPARG_BMI_gene.txt
```

A successful file contains `gene<TAB>trait<TAB>score`. A null, timed-out, or failed score keeps the
legacy `ERROR:` value. The Docker volume makes these files available on the host. Both score-only
and full RAG mode write them because score extraction always runs first. Use
`--score-output-dir data/another_directory` to select another directory under the mounted `data/`
folder.

If the score files already exist, use `--scores-dir` to skip HuGE scraping and run the remaining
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
available. Keep the input directory under `data/` so the existing Docker Compose mount makes it
available inside the container.

To run the full RAG pipeline, omit `--score-only`:

```bash
docker compose run --rm pipeline SLC30A8 T2D
```

For a full multi-pair analysis, omit `--score-only`:

```bash
docker compose run --rm pipeline "SLC30A8,PPARG" "T2D,BMI"
```

The full workflow completes every score request first. It then performs PubMed ingestion and
hybrid retrieval separately for every combination. Finally, it sends the complete score table and
the deduplicated pair-level evidence to the LLM for one combined cited analysis.

Every requested combination remains in that score table. If scraping returns a null score, a
timeout error, or another non-success status, the LLM receives `NOT AVAILABLE` and must state that
no HuGE score is available. Missing scores do not receive an evidence-strength category.

Valid scores receive one deterministic category before they reach the LLM:

- Compelling: score greater than or equal to 350
- Extreme: score from 100 to less than 350
- Very Strong: score from 30 to less than 100
- Strong: score from 10 to less than 30
- Moderate: score from 3 to less than 10
- Anecdotal: score greater than 1 and less than 3
- No Evidence: score less than or equal to 1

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

## Retrieval and grounding guarantees

- Scores are only returned from the latest successful database observation for each pair.
- The LLM never writes SQL and does not rank genes using embeddings.
- Lexical and vector rankings are merged with reciprocal-rank fusion, reranked with MedCPT, and
  capped at eight passages.
- The prompt requires inline `[S#]` and `[E#]` citations and association-not-causation language.
- The prompt requires answers and warnings to follow ASD-STE100 Simplified Technical English.
- The prompt requires each substantive biological claim to cite an eligible paper record.
- The API changes each valid inline paper marker into a direct DOI or PubMed Central paper link.
- A generated answer is withheld when eligible papers were retrieved but the model did not cite
  one inline.
- Invalid model citation IDs and stale data generate warnings in the response.
- Every answer includes source access time and model/retrieval configuration.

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

## Data and citation policy

PubMed indexed summaries are used as retrieval text. A PubMed record is eligible for generation
only when it represents a paper and has a DOI or PubMed Central paper link. The final inline
citation targets that paper link, not an abstract-only citation target. The response also returns
the PMID and PubMed record link when available.

The ingestion policy excludes MDPI and Frontiers records by known DOI prefixes, journal names, and
publisher names. It also excludes abstracts, editorials, letters, comments, news, corrections, and
retraction notices. Relevant records from Nature, Science, Cell, PNAS, Nucleic Acids Research,
Genome Biology, Genome Medicine, and The American Journal of Human Genetics receive a ranking
preference. Relevance still controls retrieval, so journal preference cannot make an unrelated
paper eligible.

Preprints remain eligible when they have a paper link. The prompt and link formatter require the
inline label `preprint result`. CMDKP sections remain available as supplemental context, but the
model cannot cite them as a paper or use them alone for a substantive biological claim.

The software does not fetch restricted full text. Generated data, model caches, diagnostics, and
credentials are excluded from version control and the Docker build context. No environment file or
environment-file sample is published with the source. After migration 002, rerun PubMed ingestion
and indexing so existing records receive the new publication metadata and eligibility fields.
