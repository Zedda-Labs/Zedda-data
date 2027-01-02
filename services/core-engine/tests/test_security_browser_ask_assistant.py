import asyncio
import http.server
import json
import os
import pathlib
import shutil
import socket
import subprocess
import threading
import time
import urllib.request

import pytest
import websockets

from schemas import StudioChatRequest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
STANDALONE_SERVER = REPO_ROOT / "apps" / "web" / ".next" / "standalone" / "server.js"


def _find_browser_binary() -> str | None:
    candidates = [
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        shutil.which("chrome"),
        shutil.which("msedge"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if c and pathlib.Path(c).is_file():
            return str(c)
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_tcp(port: int, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.15)
    raise TimeoutError(f"Service did not start listening on 127.0.0.1:{port}")


class _CDPSession:
    def __init__(self, ws_url: str):
        self.ws_url = ws_url
        self._msg_id = 0
        self._ws = None

    async def __aenter__(self):
        self._ws = await websockets.connect(self.ws_url, max_size=8 * 1024 * 1024)
        return self

    async def __aexit__(self, *args):
        if self._ws is not None:
            await self._ws.close()

    async def call(self, method: str, params: dict | None = None) -> dict:
        self._msg_id += 1
        target_id = self._msg_id
        await self._ws.send(json.dumps({"id": target_id, "method": method, "params": params or {}}))
        while True:
            raw = await asyncio.wait_for(self._ws.recv(), timeout=15.0)
            msg = json.loads(raw)
            if msg.get("id") == target_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP error {method}: {msg['error']}")
                return msg.get("result", {})

    async def eval_js(self, expr: str):
        res = await self.call(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": True},
        )
        exc = res.get("exceptionDetails")
        if exc:
            raise RuntimeError(f"Browser JS exception: {exc}")
        return res.get("result", {}).get("value")


def test_real_browser_ask_assistant_strips_deployment_secrets_and_history_metadata(tmp_path):
    """
    SEC-09 browser test: Launch the built Next.js frontend in headless Chrome/Edge,
    hydrate a project with canary deployment API keys, trigger CortexChat -> askAssistant()
    twice (to test both context & populated chat history), and verify the exact wire JSON
    sent to /api/v1/llm/studio-chat contains zero canary keys, tokens, or history metadata.
    """
    browser_bin = _find_browser_binary()
    if not browser_bin:
        pytest.skip("Chrome/Edge binary not available in test environment")
    if not STANDALONE_SERVER.is_file():
        pytest.skip(f"Next.js standalone build not found at {STANDALONE_SERVER}")

    canary_secret = "sec_live_CANARY_BROWSER_KEY_998877"
    canary_curl = f"curl -X POST https://api.example.com/api/v1/predict/dep-canary -H 'Authorization: Bearer {canary_secret}'"

    project_detail_payload = {
        "project": {
            "id": "proj-canary",
            "name": "Browser Canary Studio",
            "description": "Canary verification project",
            "current_stage": "deploy",
            "created_at": "2026-12-23T00:00:00",
            "updated_at": "2026-12-23T00:00:00",
        },
        "datasets": [
            {
                "id": "ds-canary",
                "project_id": "proj-canary",
                "name": "customers.csv",
                "original_filename": "customers.csv",
                "format": "csv",
                "stage": "raw",
                "modality": "tabular",
                "file_size_bytes": 1024,
                "row_count": 100,
                "col_count": 4,
                "profile": {
                    "rowCount": 100,
                    "colCount": 4,
                    "qualityScore": 92,
                    "detectedTargetColumn": "churn",
                    "detectedProblemType": "classification",
                    "columns": [
                        {"name": "age", "type": "integer", "nullPct": 0.0, "uniqueCount": 40, "sampleValues": [25, 34]},
                        {"name": "churn", "type": "boolean", "nullPct": 0.0, "uniqueCount": 2, "sampleValues": [0, 1]},
                    ],
                },
                "created_at": "2026-12-23T00:00:00",
            }
        ],
        "training_runs": [
            {
                "id": "run-canary",
                "projectId": "proj-canary",
                "datasetId": "ds-canary",
                "problemType": "classification",
                "targetColumn": "churn",
                "featureColumns": ["age"],
                "testSize": 0.2,
                "cvFolds": 2,
                "status": "completed",
                "leaderboard": [{"name": "Random Forest", "score": 0.94, "metric": "accuracy"}],
                "models": [
                    {
                        "id": "art-canary",
                        "name": "Random Forest",
                        "algorithm": "RandomForestClassifier",
                        "problemType": "classification",
                        "status": "trained",
                        "isBest": True,
                        "cvScore": 0.94,
                        "testScore": 0.93,
                    }
                ],
            }
        ],
        "deployments": [
            {
                "id": "dep-canary",
                "project_id": "proj-canary",
                "model_artifact_id": "art-canary",
                "version": "v1",
                "stage": "production",
                "status": "active",
                "api_key": canary_secret,
                "curl_example": canary_curl,
                "endpoint_path": "/api/v1/predict/dep-canary",
                "feature_columns": ["age"],
                "total_predictions": 42,
                "avg_latency_ms": 8.5,
                "created_at": "2026-12-23T00:00:00",
            }
        ],
        "drift_reports": [],
        "prediction_logs": [],
        "insights": [],
        "audit_logs": [],
        "logs": [],
    }

    captured_requests: list[tuple[str, dict]] = []
    lock = threading.Lock()

    next_port = _free_port()
    next_env = os.environ.copy()
    next_env["PORT"] = str(next_port)
    next_env["HOSTNAME"] = "127.0.0.1"
    next_proc = subprocess.Popen(
        ["node", str(STANDALONE_SERVER)],
        cwd=str(STANDALONE_SERVER.parent),
        env=next_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    proxy_srv = None
    chrome_proc = None
    try:
        _wait_tcp(next_port, timeout=20.0)

        class _CaptureProxyHandler(http.server.BaseHTTPRequestHandler):
            def _send_json(self, status_code: int, obj):
                data = json.dumps(obj).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.startswith("/health"):
                    self._send_json(200, {"status": "ok"})
                    return
                if self.path.startswith("/api/v1/auth/me"):
                    self._send_json(
                        200,
                        {"user": {"id": "u1", "email": "qa@example.com", "role": "admin", "org_id": "org1"}},
                    )
                    return
                if self.path == "/api/v1/projects" or self.path.startswith("/api/v1/projects?"):
                    self._send_json(200, [project_detail_payload["project"]])
                    return
                if self.path.startswith("/api/v1/projects/proj-canary"):
                    self._send_json(200, project_detail_payload)
                    return
                if self.path.startswith("/api/"):
                    self._send_json(200, [])
                    return

                # Proxy UI routes & static assets directly from built Next.js server
                req = urllib.request.Request(f"http://127.0.0.1:{next_port}{self.path}", method="GET")
                try:
                    with urllib.request.urlopen(req, timeout=10.0) as upstream:
                        body = upstream.read()
                        self.send_response(upstream.status)
                        for h, v in upstream.headers.items():
                            if h.lower() in ("transfer-encoding", "connection", "content-length"):
                                continue
                            self.send_header(h, v)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                except Exception as e:
                    self.send_error(502, str(e))

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                if self.path.startswith("/api/v1/llm/studio-chat"):
                    parsed = json.loads(raw_body)
                    with lock:
                        captured_requests.append((raw_body, parsed))
                        idx = len(captured_requests)
                    self._send_json(
                        200,
                        {"response": f"Mock Cortex answer #{idx}: Random Forest is v1 active.", "source": "mock", "success": True},
                    )
                    return
                self._send_json(200, {"ok": True})

            def log_message(self, *args):
                pass

        proxy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CaptureProxyHandler)
        proxy_port = proxy_srv.server_address[1]
        threading.Thread(target=proxy_srv.serve_forever, daemon=True).start()

        cdp_port = _free_port()
        user_data_dir = tmp_path / "chrome_profile"
        user_data_dir.mkdir(parents=True, exist_ok=True)
        chrome_proc = subprocess.Popen(
            [
                browser_bin,
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                f"--remote-debugging-port={cdp_port}",
                f"--user-data-dir={user_data_dir}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _wait_tcp(cdp_port, timeout=15.0)

        targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=5.0).read())
        page_target = next(t for t in targets if t.get("type") == "page")
        ws_url = page_target["webSocketDebuggerUrl"]

        async def _drive_browser():
            async with _CDPSession(ws_url) as cdp:
                await cdp.call("Page.enable")
                await cdp.call("Runtime.enable")
                await cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{proxy_port}/"})

                # Wait for backend hydration ("Core Engine Online" & project loaded on Home), then switch to Data Intelligence & MLOps tab
                deadline = time.monotonic() + 25.0
                opened_mlops = False
                while time.monotonic() < deadline:
                    opened_mlops = bool(
                        await cdp.eval_js(
                            """
                            (() => {
                              const txt = document.body ? (document.body.innerText || '') : '';
                              if (!txt.includes('Core Engine Online') || !txt.includes('Browser Canary Studio')) return false;
                              const mlBtn = Array.from(document.querySelectorAll('button'))
                                .find(b =>
                                  (b.textContent || '').includes('Data Intelligence') ||
                                  (b.textContent || '').includes('Data Studio') ||
                                  (b.getAttribute('aria-label') || '').includes('Data Intelligence')
                                );
                              if (!mlBtn) return false;
                              mlBtn.click();
                              return true;
                            })()
                            """
                        )
                    )
                    if opened_mlops:
                        break
                    await asyncio.sleep(0.25)
                assert opened_mlops, "Timed out waiting for project hydration / Data Intelligence tab"

                # Wait for Cortex Chat header toggle button in MLOps workspace and open CortexChat
                deadline2 = time.monotonic() + 10.0
                clicked_toggle = False
                while time.monotonic() < deadline2:
                    clicked_toggle = bool(
                        await cdp.eval_js(
                            """
                            (() => {
                              const btn = Array.from(document.querySelectorAll('button'))
                                .find(b => (b.textContent || '').includes('Cortex Chat'));
                              if (!btn) return false;
                              btn.click();
                              return true;
                            })()
                            """
                        )
                    )
                    if clicked_toggle:
                        break
                    await asyncio.sleep(0.15)
                assert clicked_toggle, "Timed out waiting for Cortex Chat toggle button in built UI"

                # Wait for dynamic CortexChat panel chunk & input field to mount
                deadline3 = time.monotonic() + 10.0
                chat_mounted = False
                while time.monotonic() < deadline3:
                    chat_mounted = bool(
                        await cdp.eval_js(
                            "Boolean(document.querySelector('input[aria-label=\"Ask Cortex\"], input[placeholder*=\"Ask about your dataset\"]'))"
                        )
                    )
                    if chat_mounted:
                        break
                    await asyncio.sleep(0.15)
                assert chat_mounted, "Timed out waiting for CortexChat input field to mount"

                async def _submit_question(text: str):
                    ok = await cdp.eval_js(
                        f"""
                        (() => {{
                          const inp = document.querySelector('input[aria-label="Ask Cortex"], input[placeholder*="Ask about your dataset"], input[placeholder*="Kuch bhi poochho"]');
                          if (!inp) return false;
                          const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
                          setter.call(inp, {json.dumps(text)});
                          inp.dispatchEvent(new Event('input', {{ bubbles: true }}));
                          return true;
                        }})()
                        """
                    )
                    assert ok, "CortexChat input field not found"
                    await asyncio.sleep(0.05)
                    sent = await cdp.eval_js(
                        """
                        (() => {
                          const inp = document.querySelector('input[aria-label="Ask Cortex"], input[placeholder*="Ask about your dataset"], input[placeholder*="Kuch bhi poochho"]');
                          if (!inp || !inp.parentElement) return false;
                          const btn = inp.parentElement.querySelector('button');
                          if (!btn || btn.disabled) return false;
                          btn.click();
                          return true;
                        })()
                        """
                    )
                    assert sent, "CortexChat send button remained disabled or missing"

                # Turn 1: initial question
                await _submit_question("What deployment is currently active?")
                t_wait = time.monotonic() + 10.0
                while time.monotonic() < t_wait:
                    with lock:
                        if len(captured_requests) >= 1:
                            break
                    await asyncio.sleep(0.1)
                assert len(captured_requests) == 1

                # Wait until mocked answer is appended to chatMessages store
                t_ans = time.monotonic() + 10.0
                while time.monotonic() < t_ans:
                    has_reply = bool(
                        await cdp.eval_js("document.body.innerText.includes('Mock Cortex answer #1')")
                    )
                    if has_reply:
                        break
                    await asyncio.sleep(0.1)

                # Turn 2: follow-up question to exercise populated chat history serialization
                await _submit_question("Summarize accuracy and deployment stage.")
                t_wait2 = time.monotonic() + 10.0
                while time.monotonic() < t_wait2:
                    with lock:
                        if len(captured_requests) >= 2:
                            break
                    await asyncio.sleep(0.1)
                assert len(captured_requests) == 2

        asyncio.run(_drive_browser())

        # Assert wire-level security properties on BOTH browser requests
        assert len(captured_requests) == 2
        for raw_body, parsed in captured_requests:
            # 1. Canary deployment secrets NEVER leave the browser
            assert canary_secret not in raw_body
            assert "CANARY_BROWSER_KEY" not in raw_body
            assert "apiKey" not in raw_body
            assert "api_key" not in raw_body
            assert "curlExample" not in raw_body
            assert "curl_example" not in raw_body

            # 2. Only whitelisted safe deployment fields are serialized
            deps = parsed["context"]["deployments"]
            assert len(deps) == 1
            assert set(deps[0].keys()).issubset(
                {"id", "modelName", "version", "stage", "status", "endpoint", "predictionCount", "createdAt"}
            )
            assert deps[0]["modelName"] == "Random Forest"
            assert deps[0]["version"] == "v1"

            # 3. Real backend Pydantic StudioChatRequest strictly accepts the browser payload
            validated = StudioChatRequest(**parsed)
            assert validated.question

        # Turn 2 includes populated history stripped strictly to {role, content} (zero message.context metadata)
        hist = captured_requests[1][1]["history"]
        assert len(hist) == 2
        for h_item in hist:
            assert set(h_item.keys()) == {"role", "content"}
            assert "context" not in h_item
            assert "id" not in h_item
            assert "timestamp" not in h_item
    finally:
        if proxy_srv is not None:
            proxy_srv.shutdown()
            proxy_srv.server_close()
        if chrome_proc is not None:
            chrome_proc.terminate()
            try:
                chrome_proc.wait(timeout=5)
            except Exception:
                chrome_proc.kill()
        if next_proc is not None:
            next_proc.terminate()
            try:
                next_proc.wait(timeout=5)
            except Exception:
                next_proc.kill()
