"""Run the multi-agent simulation and produce its log and plot."""
import argparse
import json
import logging
import os
import threading
import time
import webbrowser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agent import GridAgent, GroqClient, OllamaClient
from world import MAZE_PRESETS, MultiAgentGridWorld
from live_server import app as dashboard_app, finish_live, reset_live

from pathlib import Path


def obtenir_chemin_unique(chemin_cible: Path) -> Path:
    if not chemin_cible.exists():
        return chemin_cible

    dossier = chemin_cible.parent
    nom_base = chemin_cible.stem
    extension = chemin_cible.suffix
    compteur = 1

    while True:
        candidat = dossier / f"{nom_base} ({compteur}){extension}"
        if not candidat.exists():
            return candidat
        compteur += 1


OUTPUT_DIR = Path(__file__).resolve().parent
LOG_FILE = obtenir_chemin_unique(OUTPUT_DIR / "multi_agent_trajectory.jsonl")
PLOT_FILE = obtenir_chemin_unique(OUTPUT_DIR / "multi_agent_trajectory.png")
# Positions libres (0) dans labyrinth_9x9 et winding_11x11 (évite les murs 1)
STARTS_DEFAULT = [[1, 1], [1, 2], [1, 3], [3, 1], [5, 1]]

COLOR_PALETTE = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
                 "tab:brown", "tab:pink", "tab:gray", "tab:olive", "tab:cyan"]


def agent_color(agent_id: int) -> str:
    return COLOR_PALETTE[agent_id % len(COLOR_PALETTE)]


def choose_starts(maze: list[list[int]], count: int) -> list[list[int]]:
    """Use preferred starts where possible, then fill from free cells."""
    free = {(y, x) for y, row in enumerate(maze) for x, cell in enumerate(row)
            if cell == 0}
    selected: list[list[int]] = []
    for y, x in STARTS_DEFAULT:
        if (y, x) in free and [y, x] not in selected:
            selected.append([y, x])
            if len(selected) == count:
                return selected
    for y, row in enumerate(maze):
        for x, cell in enumerate(row):
            if cell == 0 and [y, x] not in selected:
                selected.append([y, x])
                if len(selected) == count:
                    return selected
    raise SystemExit(f"Cannot place {count} agents on this maze.")

def load_env_file() -> None:
    """Load variables defined in the project's .env file."""
    env_path = OUTPUT_DIR / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")


def preflight_check(provider: str, model: str) -> None:
    if provider == "groq" and not GROQ_API_KEY:
        raise SystemExit(f"GROQ_API_KEY is missing from {OUTPUT_DIR / '.env'} or the environment.")
    if provider == "ollama":
        import requests
        try:
            response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
            response.raise_for_status()
            models = [item.get("name", "") for item in response.json().get("models", [])]
        except (requests.RequestException, ValueError) as error:
            raise SystemExit(
                f"Ollama is unreachable at {OLLAMA_URL}: {error}. Start Ollama and try again."
            ) from error
        if model not in models:
            available = ", ".join(models) or "none"
            raise SystemExit(
                f"Local model '{model}' is missing. Available models: {available}. "
                f"Install it with: ollama pull {model}"
            )
    logging.info("%s client ready — model '%s'.", provider.capitalize(), model)


def start_dashboard() -> None:
    """Start the HTTP dashboard on the local machine only."""
    import uvicorn
    def serve() -> None:
        uvicorn.run(dashboard_app, host="127.0.0.1", port=8765, log_level="warning")

    threading.Thread(target=serve, daemon=True).start()
    time.sleep(0.7)
    webbrowser.open("http://127.0.0.1:8765")


def plot_multi(world: MultiAgentGridWorld, jsonl_path: Path = LOG_FILE,
              filepath: Path = PLOT_FILE) -> None:
    """Build plots by rereading events from the JSONL file."""
    with open(jsonl_path, "r", encoding="utf-8") as log_file:
        events = [json.loads(line) for line in log_file if line.strip()]
    fig, (map_ax, position_ax, comm_ax) = plt.subplots(1, 3, figsize=(20, 6))
    # Walls are omitted; only reachable cells are drawn.
    height = len(world.grid_initial)
    width = len(world.grid_initial[0])
    for y, row in enumerate(world.grid_initial):
        for x, cell in enumerate(row):
            if cell == 1:
                continue
            color = {0: "white", 3: "lightblue", 4: "lightgreen"}[cell]
            map_ax.add_patch(plt.Rectangle((x, y), 1, 1,
                                           facecolor=color, edgecolor="#c8cdd2"))
            if cell == 3:
                map_ax.text(x + 0.5, y + 0.5, "B", ha="center", va="center",
                            fontsize=16, weight="bold", color="blue")
            elif cell == 4:
                map_ax.text(x + 0.5, y + 0.5, "S", ha="center", va="center",
                            fontsize=16, weight="bold", color="green")

    for agent in world.agents:
        color = agent_color(agent.id)
        entries = [e for e in events if e["agent"] == agent.id]
        path = [entries[0]["pos_before"]] + [e["pos"] for e in entries] if entries else agent.trajectory
        xs = [p[1] + 0.5 for p in path]
        ys = [p[0] + 0.5 for p in path]
        map_ax.plot(xs, ys, marker="o", color=color, linewidth=2.5,
                    alpha=0.85, label=f"Agent {agent.id}")
        map_ax.scatter(xs[0], ys[0], marker="o", s=200, color=color,
                       edgecolor="black", linewidth=2, zorder=10)
        map_ax.scatter(xs[-1], ys[-1], marker="*", s=250, color=color,
                       edgecolor="black", linewidth=2, zorder=10)

    map_ax.set(xlim=(0, width), ylim=(height, 0),
                xticks=range(width + 1), yticks=range(height + 1),
                title="Trajectories")
    map_ax.set_aspect("equal")
    map_ax.grid(alpha=0.3)
    map_ax.legend(loc="upper right", fontsize=8)

    for agent in world.agents:
        color = agent_color(agent.id)
        entries = [e for e in events if e["agent"] == agent.id]
        steps = [0] + [e["step"] for e in entries]
        positions = [entries[0]["pos_before"] if entries else agent.pos] + [e["pos"] for e in entries]
        position_ax.plot(steps, [p[1] for p in positions], marker="o",
                         color=color, label=f"A{agent.id} X")
        position_ax.plot(steps, [p[0] for p in positions], marker=".",
                         linestyle="--", color=color, alpha=0.7,
                         label=f"A{agent.id} Y")
    height = len(world.grid_initial)
    width = len(world.grid_initial[0])
    position_ax.set(title="Grid coordinates by step", xlabel="Step",
                    ylabel="Coordinate (X solid, Y dashed)",
                    yticks=range(max(height, width)))
    position_ax.set_ylim(max(height, width) - 0.5, -0.5)
    position_ax.grid(alpha=0.3)
    position_ax.legend(loc="upper left", fontsize=7, ncol=2)

    n = len(world.agents)
    matrix = [[0] * n for _ in range(n)]
    for event in events:
        for receiver in event.get("recipients", []):
            matrix[event["agent"]][receiver] += 1
    comm_ax.imshow(matrix, cmap="YlOrRd", vmin=0)
    for i in range(n):
        for j in range(n):
            comm_ax.text(j, i, str(matrix[i][j]),
                         ha="center", va="center", fontsize=10)
    comm_ax.set_xticks(range(n))
    comm_ax.set_yticks(range(n))
    comm_ax.set_xticklabels([f"A{a.id}" for a in world.agents])
    comm_ax.set_yticklabels([f"A{a.id}" for a in world.agents])
    comm_ax.set(title=f"Delivered messages (total: {sum(map(sum, matrix))})",
                xlabel="Recipient", ylabel="Sender")

    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


def summarize(world: MultiAgentGridWorld) -> None:
    logging.info("═══ SUMMARY ═══")
    logging.info("Total steps                 : %d", world.step_n)
    logging.info("Scores                      : %s", {a.id: a.score for a in world.agents})
    logging.info("Messages delivered          : %d", world.metrics["messages_delivered"])
    logging.info("Messages suppressed         : %d", world.metrics["messages_suppressed"])
    logging.info("Overrides (RAG+conflicts)   : %d", world.metrics["action_overrides"])
    logging.info("Responses without an action : %d", world.metrics["action_fallbacks"])
    logging.info("Communication matrix        : %s", dict(world.communication_matrix))
    logging.info("═══ END ═══")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--same-start", action="store_true",
                   help="Start every selected agent at [1,1]")
    p.add_argument("--agents", type=int, default=5,
                   help="Number of agents (default: 5; use 2 for a lighter model test)")
    p.add_argument("--steps", type=int, default=30,
                   help="Maximum simulation steps (default: 30)")
    p.add_argument("--provider", choices=("groq", "ollama"),
                   default=os.getenv("LLM_PROVIDER", "groq"),
                   help="LLM provider (Ollama uses the local llama3.2:3b model by default)")
    p.add_argument("--maze", choices=tuple(MAZE_PRESETS), default="labyrinth_9x9",
                   help="Maze preset: simple_5x5, labyrinth_9x9, or winding_11x11")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    if args.agents < 1:
        raise SystemExit("--agents must be at least 1.")
    if args.steps < 1:
        raise SystemExit("--steps must be at least 1.")
    provider = args.provider
    model = MODEL if provider == "groq" else OLLAMA_MODEL
    preflight_check(provider, model)

    maze = MAZE_PRESETS[args.maze]
    starts = ([[1, 1]] * args.agents if args.same_start
              else choose_starts(maze, args.agents))
    logging.info("Configuration: maze=%s (%dx%d), agents=%d%s, model=%s",
                 args.maze, len(maze), len(maze[0]), args.agents,
                 " same start [1,1]" if args.same_start else "", model)

    temperature = float(os.getenv("LLM_TEMPERATURE", os.getenv("GROQ_TEMPERATURE", "0.0")))
    max_tokens = int(os.getenv("LLM_MAX_TOKENS", os.getenv("GROQ_MAX_TOKENS", "600")))
    if provider == "ollama":
        client = OllamaClient(
            base_url=OLLAMA_URL,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")),
        )
    else:
        client = GroqClient(api_key=GROQ_API_KEY, model=model,
                            temperature=temperature, max_tokens=max_tokens,
                            timeout_seconds=5)
    agents = [GridAgent(i, pos, client) for i, pos in enumerate(starts)]
    world = MultiAgentGridWorld(agents, maze_preset=args.maze)
    reset_live(model, [{"id": agent.id, "pos": list(agent.pos)} for agent in agents])
    start_dashboard()

    with open(LOG_FILE, "w", encoding="utf-8") as log_file:
        completed = False
        for _ in range(args.steps):
            logging.info("========== STEP %02d ==========", world.step_n + 1)
            previous_length = len(world.history)
            done = world.step()
            for event in world.history[previous_length:]:
                log_file.write(json.dumps(event, ensure_ascii=False) + "\n")
            log_file.flush()
            if done:
                logging.info("All agents reached the exit at step %d.", world.step_n)
                completed = True
                break
        if not completed:
            pending = [a.id for a in world.agents if not a.reached_exit]
            logging.warning("%d steps reached before all agents exited; remaining agents: %s",
                            args.steps, pending)

    summarize(world)

    plot_multi(world, LOG_FILE, PLOT_FILE)
    finish_live()
    logging.info("Log  : %s", LOG_FILE)
    logging.info("Plot : %s", PLOT_FILE)


if __name__ == "__main__":
    main()
