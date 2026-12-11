ARG PYTHON_IMAGE=python:3.11-slim-bookworm
FROM ${PYTHON_IMAGE} AS metric-assets
COPY assets.json fetch_assets.py /build/
RUN umask 022 && python /build/fetch_assets.py /opt/vinci

FROM ${PYTHON_IMAGE}
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PLAYWRIGHT_BROWSERS_PATH=/opt/browsers PATH=/usr/local/bin:/usr/bin:/bin
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates patch git libgomp1 libcairo2 poppler-utils latexmk ghostscript \
    texlive-science texlive-latex-extra texlive-pictures texlive-fonts-recommended \
    fonts-liberation fonts-dejavu-core fonts-noto-cjk lmodern build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0 torchvision==0.21.0
COPY requirements.txt /tmp/scoring-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/scoring-requirements.txt \
    && python -m playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/*
COPY --from=metric-assets /opt/vinci/ /opt/vinci/
COPY web-indent.patch /build/web-indent.patch
RUN patch -d /opt/vinci/Design2Code -p1 < /build/web-indent.patch
COPY --chmod=0444 worker.py web_blocks.py /opt/runner/
COPY --chmod=0444 web_screenshot.py /opt/vinci/Design2Code/Design2Code/metrics/screenshot_single.py
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME=/opt/vinci/models/torch \
    PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HOME=/tmp HOME_VINCI=/opt/vinci \
    PROJECT_PATH=/work PYTHONPATH=/opt/vinci/ChartMimic/chart2code:/opt/vinci/ChartMimic:/opt/vinci/Design2Code
WORKDIR /work
ENTRYPOINT ["python", "/opt/runner/worker.py"]
