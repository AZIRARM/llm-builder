Here is the English version of the documentation for your Python client:

# llm-node-client (Python stdlib, no Uvicorn)

An **autonomous** inference client/server written in pure standard Python (no `pip` dependencies, no Uvicorn, no FastAPI).

On startup, it fetches a trained model from `llm-node-api` (by its **name**), loads it entirely into RAM, and never calls the database or the Java API again. It then exposes an HTTP API with **Ollama-style NDJSON streaming** and an **OpenAPI 3.0** schema (`/openapi.json`).

## Project files

- `model.properties`: configuration of the target model, the `llm-node-api` URL, the HTTP port, and default values.
- `server.py`: `ThreadingHTTPServer` server + in-RAM *forward pass* engine (average `h0`, `tanh`/`relu` hidden layers, `softmax` with temperature).
- `README.md`: this documentation.

## Prerequisites

- **Python 3.9+** installed on the machine.
- The **`llm-node-api`** application (v5) running and reachable, with a model already created/trained.

## Configuration (`model.properties`)

```ini
[model]
name = my-tiny-llm
api_url = http://localhost:8080

[server]
host = 0.0.0.0
port = 11434

[defaults]
temperature = 1.0
max_tokens = 20
```

> **Tip:** if Ollama is already running on port `11434`, stop it or change `port` (e.g. `11435`).

## Start the server

```bash
python server.py
```

You can also pass another configuration file as an argument:

```bash
python server.py my-other-model.properties
```

## Exposed endpoints

- `GET /health`: server status and metadata of the model loaded in RAM.
- `GET /api/tags`: lists the loaded model in Ollama format.
- `GET /openapi.json`: full OpenAPI 3.0 specification.
- `POST /api/generate`: token generation as **NDJSON stream** (`stream: true` by default) or as a **single JSON** (`stream: false`).

## Example requests (`curl`)

### 1. Check that the model is loaded
```bash
curl http://localhost:11434/health
```

### 2. List the model (Ollama format)
```bash
curl http://localhost:11434/api/tags
```

### 3. Fetch the OpenAPI schema
```bash
curl http://localhost:11434/openapi.json
```

### 4. Generate with streaming (Ollama-style)
```bash
curl -N http://localhost:11434/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "model": "my-tiny-llm",
    "prompt": "bonjour comment ca va",
    "stream": true,
    "temperature": 1.0,
    "max_tokens": 10
  }'
```

### 5. Generate without streaming
```bash
curl http://localhost:11434/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "bonjour comment ca va",
    "stream": false,
    "max_tokens": 5
  }'
```