import json

from fastapi.testclient import TestClient


def _client(tmp_runs, monkeypatch):
    monkeypatch.setenv("AGENT_RUNS_DIR", tmp_runs)
    monkeypatch.setenv("AGENT_BACKEND", "sim")
    import importlib

    import server.app as app_module

    importlib.reload(app_module)
    return TestClient(app_module.app)


def test_health(tmp_runs, monkeypatch):
    c = _client(tmp_runs, monkeypatch)
    assert c.get("/health").json()["backend"] == "sim"


def test_run_streams_to_completion(tmp_runs, monkeypatch):
    c = _client(tmp_runs, monkeypatch)
    r = c.post("/api/run", json={"goal": "Open the text editor and type 'buy milk'",
                                 "verify": True, "error_rate": 0.0, "seed": 1}).json()
    rid = r["run_id"]
    saw_end = steps = 0
    status = None
    with c.stream("GET", f"/api/stream/{rid}") as s:
        for line in s.iter_lines():
            if not line or not line.startswith("data: "):
                continue
            ev = json.loads(line[6:])
            if ev.get("_end"):
                saw_end = 1
                status = ev["status"]
                break
            if "action" in ev:
                steps += 1
    assert saw_end and status == "success" and steps >= 1
    # the run is now queryable from disk
    detail = c.get(f"/api/runs/{rid}").json()
    assert detail["run_id"] == rid and detail["status"] == "success"


def test_index_page_served(tmp_runs, monkeypatch):
    c = _client(tmp_runs, monkeypatch)
    html = c.get("/").text
    assert "Control Panel" in html or "Automation Agent" in html
