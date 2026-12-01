"""OSIRIS web server — chat API + live state for the frontend.

Run:  python server.py   →   http://localhost:8765
"""
import sys
import threading

from fastapi import FastAPI
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel

from osiris import config
from osiris.agent import Agent
from osiris.agents import pick_agent
from osiris.memory import Memory
from osiris.planner import Planner
from osiris.reflection import reflect
from osiris.router import ModelRouter
from osiris.tools import build_registry

REFLECT_EVERY = 8  # user turns between automatic background reflections

try:
    llm = ModelRouter(verbose=config.DEBUG)
except RuntimeError as e:
    sys.exit(str(e))

memory = Memory(llm)
planner = Planner(llm, memory)
agent = Agent(llm, memory, build_registry(memory, planner))

app = FastAPI(title="OSIRIS")
# The API has no login and drives an agent with real tools, so it binds to loopback. That alone does not stop DNS
# rebinding: a web page can point its own hostname at 127.0.0.1 and call the API as same-origin. Reject requests
# whose Host is not one of the names the server is actually reached by.
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]
app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)


class ChatRequest(BaseModel):
    message: str


_turns = 0


def _background_reflect():
    try:
        stored = reflect(llm, memory, agent.history)
        if stored:
            print(f"[reflection] remembered {len(stored)} new fact(s)")
    except Exception as e:
        print(f"[reflection failed: {e}]")


@app.post("/api/chat")
def chat(req: ChatRequest):
    global _turns
    profile = pick_agent(req.message)
    trace: list[dict] = []
    try:
        reply = agent.run(req.message, profile=profile,
                          on_tool=lambda name, args: trace.append({"name": name, "args": args}))
        _turns += 1
        if _turns % REFLECT_EVERY == 0:  # learn in the background, never block a reply
            threading.Thread(target=_background_reflect, daemon=True).start()
        return {"reply": reply, "agent": profile.key, "tools": trace, "error": False,
                "provider": getattr(llm, "active", "")}
    except Exception as e:
        return {"reply": f"{type(e).__name__}: {e}", "agent": profile.key,
                "tools": trace, "error": True, "provider": getattr(llm, "active", "")}


@app.post("/api/reflect")
def manual_reflect():
    stored = reflect(llm, memory, agent.history)
    return {"stored": stored}


@app.post("/api/clear")
def clear_conversation():
    """Reset the session if a reply looks stuck or wrong. Long-term memories
    (remembered facts, goals, tasks) are untouched — only this chat resets."""
    agent.history.clear()
    return {"cleared": True}


@app.get("/api/state")
def state():
    return {
        "providers": llm.describe(),
        "goals": memory.list_goals(),
        "tasks": memory.list_tasks(),
        "memories": memory.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0],
    }


@app.get("/")
def index():
    return FileResponse(config.ROOT / "frontend" / "index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765)
