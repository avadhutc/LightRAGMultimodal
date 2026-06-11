# Multimodal RAG Setup Guide

LightRAG with multimodal support — fully local, no cloud API required. PDFs uploaded via the WebUI have their images, charts, and tables described by a local vision model (llava) and ingested into the knowledge graph alongside text.

## Prerequisites

- Docker + Docker Compose
- [Ollama](https://ollama.com) installed and running on the host
- NVIDIA GPU + drivers (Linux GPU path only)

---

## 1. Pull Ollama models

Three models are required. Pull them before starting Docker:

```bash
ollama pull nomic-embed-text   # 274 MB — embeddings
ollama pull qwen2.5:7b         # 4.7 GB — LLM (entity extraction, querying)
ollama pull llava:7b           # 4.7 GB — VLM (image/chart description)
```

Verify all three are present:

```bash
ollama list
```

---

## 2. Clone and configure

```bash
git clone https://github.com/avadhutc/LightRAG.git
cd LightRAG
cp env.example .env
```

The `.env` is already configured for Ollama. The key settings:

```env
# LLM
LLM_BINDING=ollama
LLM_BINDING_HOST=http://host.docker.internal:11434
LLM_MODEL=qwen2.5:7b

# Embedding
EMBEDDING_BINDING=ollama
EMBEDDING_BINDING_HOST=http://host.docker.internal:11434
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_DIM=768
EMBEDDING_USE_BASE64=false

# VLM (image/chart analysis)
VLM_PROCESS_ENABLE=true
VLM_LLM_BINDING=ollama
VLM_LLM_MODEL=llava:7b
VLM_LLM_BINDING_HOST=http://host.docker.internal:11434
VLM_LLM_TIMEOUT=900

# Multimodal — route PDFs through Docling
LIGHTRAG_PARSER=pdf:docling-iteP,docx:native-iteP,*:legacy-R
DOCLING_ENDPOINT=http://docling:5001
```

> `host.docker.internal` resolves to the host machine from inside Docker — this is how the container reaches Ollama. On Linux this is handled automatically by the `extra_hosts` entry in `docker-compose.yml`; no manual change needed.
> `VLM_LLM_TIMEOUT=900` — CPU inference with `llava:7b` can take several minutes per image. This is safe to leave at 900s on GPU too (inference will just finish much faster).
> `docling-iteP` means: image (`i`) + table (`t`) + equation (`e`) modality analysis, paragraph chunking (`P`).
> `DOCLING_ENDPOINT=http://docling:5001` uses the Docker Compose service name — do not change this to `localhost`.

---

## 3. Start containers

### CPU (Windows / Linux)

```bash
docker compose up -d
```

### GPU (Linux + NVIDIA)

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

> This override enables GPU acceleration for the **Docling** document parser container only. Ollama runs on the host and uses the GPU automatically — no changes to `.env` or the compose files are needed for Ollama GPU inference.
> For CUDA 12.1 GPUs edit `docker-compose.gpu.yml` and change the image tag to `docling-serve-cu121:main`.

Two containers start:
- `lightrag` — LightRAG API + WebUI on port 9621
- `docling` — Docling document parser on port 5001 (internal only)

Check both are running:

```bash
docker compose ps
curl http://localhost:9621/health
curl http://localhost:5001/health
```

---

## 4. Upload a PDF via WebUI

Open **http://localhost:9621** in your browser.

1. Go to **Documents → Upload**
2. Drop any PDF
3. Monitor progress in the Documents tab

What happens internally:
1. PDF is sent to Docling for parsing → extracts text blocks, images, tables, equations
2. Each image/chart/table is described by `llava:7b` running in Ollama
3. All content (text + VLM descriptions) is chunked and entity-extracted by `qwen2.5:7b` into the knowledge graph

You can watch it live:

```bash
docker compose logs lightrag -f
```

Look for lines like:
```
[docling] Parsing doc-xxx file.pdf (may take a few minutes)
[sidecar] wrote 41 blocks ... (11 tables, 68 drawings, 0 equations)
Analyzing multimodal: doc-xxx
Chunk 23 of 85 extracted 7 Ent + 11 Rel doc-xxx-mm-drawing-001
```

---

## 5. Query the knowledge graph

Use the WebUI chat, or query the API directly:

```bash
curl -s -X POST http://localhost:9621/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What do the charts show about AI investment trends?", "mode": "hybrid"}'
```

The response draws on both text and VLM-described image content.

---

## 6. Standalone script (optional)

`process_document.py` runs the full multimodal pipeline outside of Docker, writing directly to `./data/rag_storage`. Useful for batch processing or scripted ingestion.

### Setup (once per machine)

```bash
uv sync --extra api
uv pip install docling
```

On **Windows without Developer Mode**, apply patches to fix venv bugs:

```powershell
.venv\Scripts\python.exe patch_packages.py
```

This fixes three bugs in the venv packages:
1. `raganything` uses `asdict()` which misses runtime LLM config
2. `raganything` fallback returns 2-tuple but caller expects 3
3. `huggingface_hub` symlink fails with WinError 1314 on Windows

### Run

```powershell
.venv\Scripts\python.exe process_document.py "path\to\file.pdf" --parser docling --output output
```

The script reads `LLM_MODEL`, `EMBEDDING_MODEL`, and `OLLAMA_HOST` (or `--ollama-host` flag) from the environment / `.env`.

---

## Environment variable reference

| Variable | Default | Notes |
|---|---|---|
| `LLM_BINDING` | `ollama` | |
| `LLM_BINDING_HOST` | `http://host.docker.internal:11434` | Ollama host reachable from Docker |
| `LLM_MODEL` | `qwen2.5:7b` | Text LLM for extraction and queries |
| `EMBEDDING_BINDING` | `ollama` | |
| `EMBEDDING_MODEL` | `nomic-embed-text` | |
| `EMBEDDING_DIM` | `768` | Must match the model (nomic=768) |
| `EMBEDDING_USE_BASE64` | `false` | Must be `false` for Ollama |
| `VLM_PROCESS_ENABLE` | `true` | Master switch for image analysis |
| `VLM_LLM_BINDING` | `ollama` | |
| `VLM_LLM_MODEL` | `llava:7b` | Vision model for image/chart description |
| `VLM_LLM_BINDING_HOST` | `http://host.docker.internal:11434` | Works on Linux via `extra_hosts` in compose |
| `VLM_LLM_TIMEOUT` | `900` | Seconds; CPU needs ~5 min/image, harmless on GPU |
| `LIGHTRAG_PARSER` | `pdf:docling-iteP,...` | Routes PDFs to Docling with full modality |
| `DOCLING_ENDPOINT` | `http://docling:5001` | Internal Docker service name — do not change |

---

## Troubleshooting

**Ollama connection refused from Docker**
Ensure Ollama is running on the host (`ollama serve` or the desktop app). The container reaches it via `host.docker.internal:11434` — this works automatically on Windows/Mac Docker Desktop. On Linux, add `--add-host=host.docker.internal:host-gateway` to the Docker run command or the compose file.

**Wrong embedding dimension error on startup**
`EMBEDDING_DIM` must match the model: `nomic-embed-text`=768, `bge-m3`=1024, `text-embedding-3-large`=3072. Mismatch causes a startup error.

**Docling parse fails with HTTP 404**
Wrong image. Ensure `docker-compose.yml` uses `ghcr.io/docling-project/docling-serve:main`, not `ghcr.io/ds4sd/docling-serve:latest` (different API version).

**No images extracted from PDF**
Check `LIGHTRAG_PARSER` includes the `i` flag (e.g. `pdf:docling-iteP`). Without `i`, images are skipped even with `VLM_PROCESS_ENABLE=true`.

**VLM not using llava**
If `VLM_LLM_*` variables are missing, the VLM role falls back to the base `LLM_MODEL`. Set `VLM_LLM_BINDING=ollama` and `VLM_LLM_MODEL=llava:7b` explicitly.

**process_document.py: `role_llm_funcs` KeyError**
Run `patch_packages.py` to fix the `asdict()` bug in `raganything/modalprocessors.py`.

**process_document.py: `not enough values to unpack`**
Run `patch_packages.py` to fix the 2-tuple → 3-tuple fallback return bug in `raganything/modalprocessors.py`.
