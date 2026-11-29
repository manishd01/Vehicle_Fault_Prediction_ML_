
# ==========================================

# syntax=docker/dockerfile:1

# ==========================================
# STAGE 1: Build Python wheel
# ==========================================
FROM python:3.11-slim AS builder

WORKDIR /build

RUN python -m pip install --no-cache-dir \
    build setuptools wheel

COPY pyproject.toml .
COPY src/ ./src/

RUN python -m build --wheel


# ==========================================
# STAGE 2: Runtime image
# ==========================================
FROM python:3.11-slim

WORKDIR /app

# ------------------------------------------
# 1. Install CPU-only PyTorch FIRST
# This layer stays cached when requirements.txt changes.
# ------------------------------------------
RUN --mount=type=cache,id=vehicle-fault-pip-cache,target=/root/.cache/pip,sharing=locked \
    python -m pip install torch \
    --index-url https://download.pytorch.org/whl/cpu


# ------------------------------------------
# 2. Install application dependencies
# Only this layer needs rebuilding when
# requirements.txt changes.
# ------------------------------------------
COPY requirements.txt .

RUN --mount=type=cache,id=vehicle-fault-pip-cache,target=/root/.cache/pip,sharing=locked \
    python -m pip install -r requirements.txt


# ------------------------------------------
# 3. Install project wheel
# ------------------------------------------
COPY --from=builder /build/dist/ /tmp/wheels/

RUN python -m pip install --no-cache-dir /tmp/wheels/*.whl && \
    rm -rf /tmp/wheels


# ------------------------------------------
# 4. Copy runtime configurations
# ------------------------------------------
COPY configs/ ./configs/


# ------------------------------------------
# 5. Runtime environment
# ------------------------------------------
ENV PYTHONPATH=/app

CMD ["bash"]

# --------------------------------------


# # syntax=docker/dockerfile:1

# FROM python:3.11-slim

# WORKDIR /app

# # Keep this layer independent of source-code changes
# COPY requirements.txt .

# # Cache downloaded Python packages persistently in BuildKit
# RUN --mount=type=cache,id=vehicle-fault-pip-cache,target=/root/.cache/pip,sharing=locked \
#     python -m pip install --upgrade pip && \
#     python -m pip install -r requirements.txt

# # Install CPU-only PyTorch using the same cache
# RUN --mount=type=cache,id=vehicle-fault-pip-cache,target=/root/.cache/pip,sharing=locked \
#     python -m pip install torch \
#     --index-url https://download.pytorch.org/whl/cpu

# # Source code changes should not invalidate dependency layers
# COPY . .

# ENV PYTHONPATH=/app

# CMD ["bash"]

