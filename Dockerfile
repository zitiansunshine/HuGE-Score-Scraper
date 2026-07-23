FROM mcr.microsoft.com/playwright/python:v1.60.0-noble

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/model-cache

COPY requirements.txt ./

RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY huge_rag ./huge_rag
COPY migrations ./migrations
COPY benchmarks ./benchmarks
COPY scraper.py streamlit_app.py ./

RUN pip install --no-cache-dir --no-deps -e .

CMD ["python", "scraper.py"]
