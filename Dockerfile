# Kisan Smriti (Team Snack Overflow, author: tallamSai) with Param 2 Embedding running inside the container (official open weights).
# The weights are gated on Hugging Face: pass a read token that has access as HF_TOKEN.
#   docker build -t kisan-smriti .
#   docker run -p 8501:8501 -e HF_TOKEN=... kisan-smriti
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface PARAM_BACKEND=local PYTHONUTF8=1 \
    PYTHONPATH=/home/user/app/src
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt && \
    pip install --no-cache-dir --user torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir --user transformers==5.27.1 safetensors==0.8.0 huggingface_hub==2.7.0

COPY --chown=user . .

EXPOSE 8501
# Fetch the Param 2 weights in the background so the first question is fast, then start the app.
CMD python -c "from huggingface_hub import snapshot_download as d; from kisan_smriti.local_param2 import MODEL_ID, REVISION; d(MODEL_ID, revision=REVISION)" & \
    streamlit run src/app/main.py --server.port 8501 --server.address 0.0.0.0
