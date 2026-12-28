import configparser
import json
import math
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def load_config(path="model.properties"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fichier de configuration introuvable : {path}")
    parser = configparser.ConfigParser()
    parser.read(path, encoding="utf-8")
    return {
        "model_name": parser.get("model", "name").strip(),
        "api_url": parser.get("model", "api_url").strip().rstrip("/"),
        "host": parser.get("server", "host", fallback="0.0.0.0").strip(),
        "port": parser.getint("server", "port", fallback=11434),
        "default_temperature": parser.getfloat("defaults", "temperature", fallback=1.0),
        "default_max_tokens": parser.getint("defaults", "max_tokens", fallback=20),
    }


def fetch_json(url):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


class InMemoryLLM:
    def __init__(self, model_config, nodes):
        self.id = model_config["id"]
        self.name = model_config["name"]
        self.activation = (model_config.get("activation") or "tanh").lower()
        self.embedding_dim = int(model_config.get("embeddingDim") or 64)
        self.vocab = model_config.get("vocab") or []

        self.embeddings = {}
        hidden_by_layer = {}
        output_nodes = []

        for node in nodes:
            role = node.get("role")
            if role == "INPUT" and node.get("token") is not None:
                self.embeddings[node["token"].lower()] = node.get("weights") or []
            elif role == "HIDDEN":
                layer = int(node.get("layer", 0))
                hidden_by_layer.setdefault(layer, []).append(node)
            elif role == "OUTPUT":
                output_nodes.append(node)

        self.hidden_layers = []
        for layer_idx in sorted(hidden_by_layer.keys()):
            layer_nodes = sorted(hidden_by_layer[layer_idx], key=lambda n: n.get("indexInLayer", 0))
            self.hidden_layers.append([
                (n.get("weights") or [], float(n.get("bias") or 0.0))
                for n in layer_nodes
            ])

        output_nodes.sort(key=lambda n: n.get("indexInLayer", 0))
        self.output_layer = [
            (n.get("token") or "", n.get("weights") or [], float(n.get("bias") or 0.0))
            for n in output_nodes
        ]
        self.loaded_at = datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _dot(a, b):
        length = min(len(a), len(b))
        total = 0.0
        for i in range(length):
            total += a[i] * b[i]
        return total

    def _activate(self, x):
        if self.activation == "relu":
            return x if x > 0.0 else 0.0
        return math.tanh(x)

    @staticmethod
    def _softmax(logits, temperature):
        t = 1.0 if temperature <= 0.0 else temperature
        scaled = [v / t for v in logits]
        m = max(scaled)
        exps = [math.exp(v - m) for v in scaled]
        s = sum(exps)
        return [v / s for v in exps]

    @staticmethod
    def tokenize(prompt):
        cleaned = (prompt or "").strip()
        if not cleaned:
            return []
        return cleaned.split()

    def _average_embedding(self, tokens):
        acc = [0.0] * self.embedding_dim
        count = 0
        for tok in tokens:
            vec = self.embeddings.get(tok.lower())
            if vec is not None:
                for i in range(min(self.embedding_dim, len(vec))):
                    acc[i] += vec[i]
                count += 1
        if count > 0:
            acc = [v / count for v in acc]
        return acc

    def predict_next(self, prompt, temperature=1.0):
        tokens = self.tokenize(prompt)
        h = self._average_embedding(tokens)

        for layer in self.hidden_layers:
            nxt = []
            for weights, bias in layer:
                z = self._dot(weights, h) + bias
                nxt.append(self._activate(z))
            h = nxt

        if not self.output_layer:
            return "", {}

        logits = [self._dot(w, h) + b for _, w, b in self.output_layer]
        probs = self._softmax(logits, temperature)

        best_idx = 0
        prob_map = {}
        for i, (tok, _, _) in enumerate(self.output_layer):
            prob_map[tok] = probs[i]
            if probs[i] > probs[best_idx]:
                best_idx = i

        return self.output_layer[best_idx][0], prob_map


def build_openapi_spec(model_name, port):
    return {
        "openapi": "3.0.3",
        "info": {
            "title": "llm-node-client",
            "version": "1.0.0",
            "description": f"Serveur d'inference autonome en memoire pour le modele {model_name} (stream NDJSON facon Ollama)."
        },
        "servers": [{"url": f"http://localhost:{port}"}],
        "paths": {
            "/health": {
                "get": {
                    "summary": "Etat du serveur et du modele charge",
                    "responses": {"200": {"description": "OK"}}
                }
            },
            "/api/tags": {
                "get": {
                    "summary": "Liste le modele charge en memoire (format Ollama)",
                    "responses": {"200": {"description": "OK"}}
                }
            },
            "/api/generate": {
                "post": {
                    "summary": "Genere une reponse en streaming NDJSON ou en JSON unique",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["prompt"],
                                    "properties": {
                                        "model": {"type": "string", "example": model_name},
                                        "prompt": {"type": "string", "example": "bonjour comment ca va"},
                                        "stream": {"type": "boolean", "default": True},
                                        "temperature": {"type": "number", "default": 1.0},
                                        "max_tokens": {"type": "integer", "default": 20}
                                    }
                                }
                            }
                        }
                    },
                    "responses": {
                        "200": {"description": "Stream application/x-ndjson ou application/json"}
                    }
                }
            },
            "/openapi.json": {
                "get": {
                    "summary": "Schema OpenAPI 3.0",
                    "responses": {"200": {"description": "OK"}}
                }
            }
        }
    }


def make_handler(model, cfg):
    openapi_spec = build_openapi_spec(model.name, cfg["port"])

    class LLMHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, code, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            sys.stdout.write(f"[{self.log_date_time_string()}] {format % args}\n")

        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            if path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "model": model.name,
                    "model_id": model.id,
                    "vocab_size": len(model.vocab),
                    "hidden_layers": len(model.hidden_layers),
                    "loaded_at": model.loaded_at,
                })
            elif path == "/api/tags":
                self._send_json(200, {
                    "models": [{
                        "name": model.name,
                        "model": model.name,
                        "modified_at": model.loaded_at,
                        "details": {
                            "format": "llm-node-api",
                            "activation": model.activation,
                            "embedding_dim": model.embedding_dim,
                        }
                    }]
                })
            elif path == "/openapi.json":
                self._send_json(200, openapi_spec)
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            path = urllib.parse.urlparse(self.path).path
            if path != "/api/generate":
                self._send_json(404, {"error": "Not found"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"
                data = json.loads(raw)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"JSON invalide : {exc}"})
                return

            prompt = data.get("prompt")
            if not prompt or not str(prompt).strip():
                self._send_json(400, {"error": "Le champ 'prompt' est obligatoire."})
                return

            stream = data.get("stream", True)
            temperature = float(data.get("temperature", cfg["default_temperature"]))
            max_tokens = int(data.get("max_tokens", cfg["default_max_tokens"]))
            max_tokens = max(1, max_tokens)

            if not stream:
                generated = []
                ctx = str(prompt)
                for _ in range(max_tokens):
                    tok, _ = model.predict_next(ctx, temperature=temperature)
                    if not tok:
                        break
                    generated.append(tok)
                    ctx = f"{ctx} {tok}"
                self._send_json(200, {
                    "model": model.name,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "response": " ".join(generated),
                    "done": True,
                })
                return

            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            ctx = str(prompt)
            try:
                for i in range(max_tokens):
                    tok, _ = model.predict_next(ctx, temperature=temperature)
                    if not tok:
                        break
                    chunk = ("" if i == 0 else " ") + tok
                    line = json.dumps({
                        "model": model.name,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "response": chunk,
                        "done": False,
                    }, ensure_ascii=False) + "\n"
                    self.wfile.write(line.encode("utf-8"))
                    self.wfile.flush()
                    ctx = f"{ctx} {tok}"

                done_line = json.dumps({
                    "model": model.name,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "response": "",
                    "done": True,
                }, ensure_ascii=False) + "\n"
                self.wfile.write(done_line.encode("utf-8"))
                self.wfile.flush()
            except BrokenPipeError:
                pass

    return LLMHandler


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else "model.properties"
    cfg = load_config(config_path)

    encoded_name = urllib.parse.quote(cfg["model_name"], safe="")
    model_url = f"{cfg['api_url']}/api/models/by-name/{encoded_name}"
    print(f"Chargement du modele '{cfg['model_name']}' depuis {model_url} ...")

    try:
        model_config = fetch_json(model_url)
        nodes_url = f"{cfg['api_url']}/api/models/{model_config['id']}/nodes"
        nodes = fetch_json(nodes_url)
    except urllib.error.URLError as exc:
        print(f"Erreur lors de la recuperation du modele : {exc}", file=sys.stderr)
        sys.exit(1)

    model = InMemoryLLM(model_config, nodes)
    print(
        f"Modele charge en RAM : name={model.name}, id={model.id}, "
        f"vocab={len(model.vocab)}, layers={len(model.hidden_layers)}, "
        f"nodes={len(nodes)}"
    )

    server = ThreadingHTTPServer((cfg["host"], cfg["port"]), make_handler(model, cfg))
    print(f"Serveur HTTP pret sur http://{cfg['host']}:{cfg['port']} (OpenAPI: /openapi.json)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArret du serveur.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
