FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
RUN pip install --no-cache-dir \
    fastapi uvicorn python-multipart \
    streamlit openai qdrant-client numpy \
    pydantic pydantic-settings python-dotenv \
    pymupdf httpx structlog redis \
    python-docx python-pptx openpyxl \
    beautifulsoup4 striprtf ebooklib odfpy

COPY . .
ENV PYTHONPATH=/app/src
