"""Dockerfile for bat model compressor"""
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY quantization.py weight_sharing.py bat.py example.py ./

# Default command: show help
ENTRYPOINT ["python", "bat.py"]
CMD ["--help"]
