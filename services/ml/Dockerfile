# CreditAI ML service. Inference needs no torch (GraphSAGE runs in NumPy at serve time);
# set INSTALL_TORCH=1 to build an image that can also retrain with GraphSAGE.
FROM python:3.12-slim

ARG INSTALL_TORCH=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    CREDITAI_ARTIFACTS=/srv/artifacts CREDITAI_DATA=/srv/data

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY creditai_ml ./creditai_ml
COPY app ./app
COPY configs ./configs
RUN pip install . && if [ "$INSTALL_TORCH" = "1" ]; then \
      pip install torch --index-url https://download.pytorch.org/whl/cpu; fi

RUN useradd --create-home creditai && mkdir -p /srv/artifacts /srv/data && chown -R creditai /srv
USER creditai
EXPOSE 8001
HEALTHCHECK --interval=15s --timeout=3s CMD curl -fs http://localhost:8001/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "2"]
