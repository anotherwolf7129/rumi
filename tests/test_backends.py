"""Check the local-model backends against a fake server on localhost."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from rumi import Mind
from rumi.backends import OllamaBackend, OpenAICompatibleBackend, role_of


def reply_for(role):
    return {
        "intuition": json.dumps({"answer": "local answer", "confidence": 0.9}),
        "critic": json.dumps({"flaw": None, "severity": 0}),
        "predict": "<think>hmm, let me guess</think>They will say thanks.",
        "consolidate": json.dumps({"beliefs": [{"belief": "JP likes rivers", "confidence": 0.7, "sources": [1]}]}),
    }.get(role, "{}")


@pytest.fixture
def server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body, dict(self.headers)))
            system = next((m["content"] for m in body["messages"] if m["role"] == "system"), "")
            text = reply_for(role_of(system))
            if self.path == "/api/chat":
                out = {"message": {"role": "assistant", "content": text}, "done": True}
            else:
                out = {"choices": [{"message": {"role": "assistant", "content": text}}]}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_port}", requests
    httpd.shutdown()


def test_ollama_backend_runs_a_full_turn(server):
    url, requests = server
    m = Mind(OllamaBackend(model="qwen2.5:7b", host=url))
    r = m.step("I like walking by the river")
    assert r.answer == "local answer"
    assert all(path == "/api/chat" for path, _, _ in requests)
    by_role = {role_of(b["messages"][0]["content"]): b for _, b, _ in requests}
    assert by_role["intuition"]["format"] == "json"  # JSON mode for structured replies
    assert "format" not in by_role["predict"]  # free text stays free
    assert by_role["intuition"]["model"] == "qwen2.5:7b" and by_role["intuition"]["stream"] is False
    # thinking tags from reasoning models are stripped
    assert m.cerebellum.prediction == "They will say thanks."
    report, _ = m.sleep()
    assert report.beliefs == ["JP likes rivers"]


def test_openai_compatible_backend(server):
    url, requests = server
    b = OpenAICompatibleBackend(model="my-model", base_url=url + "/v1", api_key="secret")
    m = Mind(b)
    assert m.step("hello").answer == "local answer"
    path, body, headers = requests[0]
    assert path == "/v1/chat/completions" and body["model"] == "my-model"
    assert headers.get("Authorization") == "Bearer secret"


def test_clear_error_when_server_is_not_running():
    b = OllamaBackend(host="http://127.0.0.1:9")
    with pytest.raises(RuntimeError, match="Is the model server running"):
        b.complete("hi", system="[role:predict]")
