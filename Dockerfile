FROM python:3.10-slim

WORKDIR /smartCheck-in

COPY requirements.txt ./
COPY .env ./
COPY src/ ./src/

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple

RUN pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu

RUN pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

EXPOSE 26006

CMD ["python", "-m", "src.api", "--host", "0.0.0.0", "--port", "26006", "--workers", "1"]