# Thin image for reproducing the judge-bias results from the committed cache.
# No API key is baked in; inject at runtime only when making live calls, e.g.
#   docker build -t judge-bias .
#   docker run --rm judge-bias                         # cache-only repro, no key
#   docker run --rm -e GROQ_API_KEY=... -e GEMINI_API_KEY=... judge-bias \
#       python scripts/run_position.py                 # live calls (key via -e)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

WORKDIR /app

# Install dependencies first (better layer caching); README is referenced by pyproject.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[dev]"

# Copy the rest, including the committed cache and processed data for key-free repro.
COPY . .

# Default: reproduce the headline results from committed outputs (no network, no key).
CMD ["python", "scripts/make_report.py"]
