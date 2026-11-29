FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY quantization.py weight_sharing.py bat.py example.py ./

ENTRYPOINT ["python", "bat.py"]
CMD ["--help"]
