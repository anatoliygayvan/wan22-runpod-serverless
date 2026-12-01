FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/runpod-volume/huggingface \
    TOKENIZERS_PARALLELISM=true

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg wget unzip git libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade torch torchvision torchaudio && \
    pip install --no-cache-dir -r requirements.txt

# Pre-download RIFE v4.26 interpolation weights
RUN wget -q https://huggingface.co/thornmaze/RIFE/resolve/main/RIFEv4.26_0921.zip -O RIFEv4.26_0921.zip \
    && unzip -o RIFEv4.26_0921.zip \
    && rm RIFEv4.26_0921.zip

COPY lora_loader.py pipeline.py handler.py ./
COPY model ./model

CMD ["python", "-u", "handler.py"]
