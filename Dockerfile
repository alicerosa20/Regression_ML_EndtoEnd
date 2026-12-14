# Use slim Python base image
FROM python:3.11-slim

# Unbuffered logs (so prints reach CloudWatch promptly), precompiled bytecode
ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Install uv (dependency manager) from its official image, pinned
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

# Set working directory inside container
WORKDIR /app

# Install dependencies first, from the lockfile only (better caching)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy project files (filtered by .dockerignore)
COPY . .

# Use the project's virtualenv directly
ENV PATH="/app/.venv/bin:$PATH"

# Expose FastAPI default port
EXPOSE 8000

# Command to run API with Uvicorn
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
