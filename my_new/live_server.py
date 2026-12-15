"""Small local server for the live simulation dashboard."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse

app = FastAPI(docs_url=None, redoc_url=None)
_lock = threading.Lock()
_events: list[dict[str, Any]] = []
_state: dict[str, Any] = {"running": False, "step": 0, "agents": [], "model": ""}


@app.get("/")
def dashboard():
    return FileResponse(Path(__file__).with_name("discussion.html"))


@app.get("/api/state")
def get_state():
    with _lock:
        return dict(_state)


@app.get("/api/events")
def get_events(after: int = 0):
    with _lock:
        return {"events": _events[after:], "next": len(_events)}


def reset_live(model: str, agents: list[dict]) -> None:
    with _lock:
        _events.clear()
        _state.update(running=True, step=0, model=model, agents=agents)


def publish_event(event: dict[str, Any]) -> None:
    with _lock:
        _events.append(dict(event))
        if "step" in event:
            _state["step"] = event["step"]


def finish_live() -> None:
    with _lock:
        _state["running"] = False
