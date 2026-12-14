# GeoTIFF Studio

A local-first web viewer for exploring and analyzing GeoTIFF imagery. The project runs without an AI model or external inference service.

## Project layout

```text
frontend/   React/Vite viewer
backend/    FastAPI raster and analysis API
storage/    Runtime uploads and cached raster files
config/     Shared project settings
```

Generated dependencies and build output are intentionally excluded from version control.

## Requirements

- Node.js 20+
- Python 3.11+
- Rasterio/GDAL system dependencies

## Configure the project

Edit [`config/project.json`](./config/project.json) to change application settings, including backend/frontend ports, storage limits, raster tile and preview settings, GDAL settings, and upload chunking/retry behavior.

## Start the backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Windows PowerShell:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## Start the frontend

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL, normally `http://127.0.0.1:5173`. The development server proxies `/api` to the backend.

## Build and transfer an offline Docker image

Build and export the application image while online:

```bash
docker build -t geotiff-studio:offline .
docker save -o geotiff-studio-offline.tar geotiff-studio:offline
```

Transfer `geotiff-studio-offline.tar` to the offline machine, then load and run it:

```bash
docker load -i geotiff-studio-offline.tar
docker run -d --name geotiff-studio --restart unless-stopped \
  -p 8000:8000 -v geotiff-storage:/app/storage \
  geotiff-studio:offline
```

Open `http://localhost:8000`. The published port should match `backend.port` in `config/project.json`.

## Common commands

```bash
# Frontend
cd frontend
npm run dev
npm run build
npm run lint
npm run preview

# Backend
cd backend
python main.py
curl http://127.0.0.1:8000/api/health
```


## GeoAI (Ollama-only, text chat)

GeoAI is an optional offline text assistant. It connects only to the Ollama native API (`/api/tags`, `/api/ps`, and `/api/chat`). It has no OpenAI-compatible/vLLM path and no image or document attachment controls. GeoAI can receive the active viewer's metadata and already-computed ROI/pixel statistics; it does not upload the full GeoTIFF.

The configuration follows the supplied Docker reference:

- Ollama URL: `http://10.61.247.142:11435`
- Model: `qwen3-vl:32b-instruct`
- Keep-alive: `5m`

These values are in `config/project.json`. Environment variables override them:

```bash
export OLLAMA_URL=http://10.61.247.142:11435
export OLLAMA_CHAT_MODEL=qwen3-vl:32b-instruct
export OLLAMA_KEEP_ALIVE=5m
```

The Linux host/container running GeoTIFF Studio must be able to reach the Ollama host and port. Check connectivity with `curl http://10.61.247.142:11435/api/tags`. The Ollama model must already be installed on the Ollama system (`ollama list`).

GeoAI endpoints: `/api/geoai/health`, `/api/geoai/config`, and `/api/geoai/chat`.
