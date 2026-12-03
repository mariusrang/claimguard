# ClaimGuard demo image (CPU, Python 3.11, runs as a non-root user).
#
# Two images from the same file:
#
#   docker build -t claimguard .                          # light: rule-based baseline on a sample (~1 min)
#   docker build -t claimguard-full --build-arg FULL=1 .  # full system: my fine-tuned verifier + SciFact
#
#   docker run --rm -p 7860:7860 claimguard-full          -> http://localhost:7860
#
# FULL=1 downloads at BUILD time everything the full system needs (SciFact, my verifier from
# the Hugging Face hub with its sha256 check, the BGE and MiniLM models) and builds the dense
# index, so the container starts with the same system as in the report and needs no internet.
# The light image says on its page that it runs the offline baseline.
#
# Instead of FULL=1 you can also mount your own folders on the light image:
#   docker run --rm -p 7860:7860 -e CLAIMGUARD_CONFIG=configs/config.yaml \
#     -v "$(pwd)/models:/app/models" -v "$(pwd)/data/processed:/app/data/processed" claimguard

FROM python:3.11-slim

ARG FULL=0
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SERVER_NAME=0.0.0.0 \
    PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HOME=/app/.cache/huggingface \
    CLAIMGUARD_CONFIG=configs/config.yaml

# a normal user: the app does not need root, and a web server should not run as root
RUN useradd --create-home --uid 1000 app
WORKDIR /app

# CPU-only torch first (the default wheel ships CUDA libraries and is several GB bigger),
# then the exact versions on which the tests pass (requirements-lock.txt, Python 3.11)
RUN pip install torch==2.15.0 --index-url ${TORCH_INDEX}
COPY requirements-lock.txt .
RUN pip install -r requirements-lock.txt

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-deps -e .

COPY configs ./configs
COPY data/sample ./data/sample
COPY data/french_bank ./data/french_bank
COPY data/scripts ./data/scripts
COPY models ./models
COPY scripts ./scripts
COPY app.py ./

# the toy corpus is always there (offline mode + examples)
RUN python data/scripts/preprocess.py --raw data/sample --out data/processed/sample

# FULL=1: data, my verifier (sha256 checked), the retrieval models and the dense index
RUN if [ "$FULL" = "1" ]; then \
      python data/scripts/download.py && \
      python data/scripts/preprocess.py --raw data/raw/scifact --out data/processed/scifact && \
      python scripts/download_weights.py && \
      python -c "from claimguard.pipeline import build_pipeline; from claimguard.utils import load_config; \
p = build_pipeline(load_config('configs/config.yaml')); print(p.verify_claim('Statins reduce LDL cholesterol.').decision)" ; \
    fi && \
    mkdir -p logs /app/.cache && chown -R app:app /app

USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860', timeout=4)"
CMD ["python", "app.py"]
