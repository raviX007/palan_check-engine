FROM python:3.11-slim

# psycopg2-binary and some ML packages need gcc/libpq
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid appuser --shell /bin/bash --create-home appuser

WORKDIR /app

# Install dependencies before copying source — better layer caching
COPY pyproject.toml .
RUN pip install --no-cache-dir -e .

# Copy source (includes prompt .txt fallbacks under app/prompts/)
COPY --chown=appuser:appuser . .

# Create uploads + data dirs owned by appuser
RUN mkdir -p /app/uploads /app/data && chown -R appuser:appuser /app/uploads /app/data

# os.environ takes precedence over the baked-in .env file in pydantic-settings,
# so this wins over any UPLOAD_DIR value in .env.
ENV UPLOAD_DIR=/app/uploads

USER appuser

EXPOSE 8081

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8081"]
