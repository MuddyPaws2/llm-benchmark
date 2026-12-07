import csv
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import run_bench


def test_normalize_base_url():
    assert run_bench._normalize_base_url("http://localhost:1234") == \
        "http://localhost:1234/v1"
    assert run_bench._normalize_base_url("http://localhost:1234/v1/") == \
        "http://localhost:1234/v1"


def test_run_benchmark_smoke(tmp_path, monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({
                "object": "list",
                "data": [{"id": "smoke-model", "object": "model"}],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            events = [
                {"choices": [{"index": 0, "delta": {"content": "42"},
                              "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {},
                              "finish_reason": "stop"}]},
            ]
            body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
            body += "data: [DONE]\n\n"
            encoded = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, _format, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            run_bench, "BASE_URL", f"http://127.0.0.1:{server.server_port}/v1"
        )
        monkeypatch.setattr(run_bench, "API_KEY", "test")
        monkeypatch.setattr(run_bench, "MODELS", {
            "smoke": {
                "served_model": "smoke-model",
                "quant": "test",
                "thinking": False,
            },
        })
        monkeypatch.setattr(run_bench, "WARMUP_RUNS", 0)
        monkeypatch.setattr(run_bench, "SCORED_REPEATS", 1)
        monkeypatch.setattr(run_bench, "OUTPUT_DIR", tmp_path / "results")
        monkeypatch.setattr(run_bench, "CSV_PATH", tmp_path / "results" / "runs.csv")
        monkeypatch.setattr(
            run_bench, "JSONL_PATH", tmp_path / "results" / "transcripts.jsonl"
        )
        (tmp_path / "cases.json").write_text(json.dumps([{
            "id": "smoke",
            "category": "math",
            "scoring": "exact",
            "prompt": "What is the answer?",
            "expected": "42",
        }]))

        run_bench.run_benchmark()

        with (tmp_path / "results" / "runs.csv").open(newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
        assert len(rows) == 1
        assert rows[0]["valid"] == "True"
        assert rows[0]["score_raw"] == "5.0"
        transcript = json.loads(
            (tmp_path / "results" / "transcripts.jsonl").read_text()
        )
        assert transcript["response"] == "42"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
