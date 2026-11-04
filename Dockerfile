FROM python:3.11-slim

# Install system packages (ffmpeg is required for Whisper & Pydub)
RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and install Python packages
COPY requirements.txt .
# Install PyTorch CPU-only first to prevent downloading 2GB+ CUDA binaries on cloud build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt uvicorn fastapi python-multipart

# Pre-download Whisper base model and Sentence-Transformers so runtime is fast
RUN python -c "import whisper; whisper.load_model('base')"
RUN python -c "from langchain_huggingface import HuggingFaceEmbeddings; HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')"

# Copy project code
COPY . .

# Create necessary runtime directories
RUN mkdir -p data downloads static

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Expose FastAPI server port
EXPOSE 8000

# Default startup command (FastAPI server hosting Web UI) - dynamic port for PaaS support
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}"]

