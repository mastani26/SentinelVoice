
FROM python:3.10.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SENTINEL_HOST=0.0.0.0 \
    SENTINEL_PORT=8000 \
    SENTINEL_HISTORY_DB=/app/data/audit_history.db

WORKDIR /app

# Install pinned Python dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source and automated tests
COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md ./

# Create persistent-data mount point
RUN mkdir -p /app/data

# Execute automated tests during image build
RUN python -m unittest discover -s tests -v

# FastAPI console
EXPOSE 8000

# Default container execution: synthetic evaluation
CMD ["python", "-m", "src.cli", "evaluate", "--calls", "1000"]
