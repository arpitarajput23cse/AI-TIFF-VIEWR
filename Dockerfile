FROM node:22-bookworm-slim AS frontend-build

WORKDIR /workspace
COPY frontend/package.json frontend/package-lock.json ./frontend/
COPY config/project.json ./config/project.json
WORKDIR /workspace/frontend
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS app

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY backend/ ./backend/
COPY config/ ./config/
COPY --from=frontend-build /workspace/frontend/dist ./frontend/dist

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

CMD ["python", "backend/main.py"]
