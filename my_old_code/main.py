"""Lance la simulation multi-agents et produit le journal et le graphique."""
import argparse
import json
import logging
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests

from agent import GridAgent, OllamaClient
from world import MultiAgentGridWorld

OUTPUT_DIR = Path(__file__).resolve().parent
LOG_FILE = OUTPUT_DIR / "trajectoire_multi.jsonl"
PLOT_FILE = OUTPUT_DIR / "trajectoire_multi.png"

STARTS_DEFAULT = [[1, 1], [1, 2], [1, 3], [2, 1], [3, 1]]
STARTS_SAME = [[1, 1], [1, 1]]
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
MODEL = os.getenv("REACT_MODEL", "llama3.2:3b")


def preflight_check() -> None:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        models = [m.get("name", "") for m in r.json().get("models", [])]
    except Exception as e:
        raise SystemExit(f"❌ Ollama inaccessible à {OLLAMA_URL} : {e}") from e
    if MODEL not in models:
        raise SystemExit(f"❌ Modèle '{MODEL}' absent. Disponibles : {', '.join(models)}")
    logging.info("✅ Ollama OK — modèle '%s'", MODEL)


def plot_multi(world: MultiAgentGridWorld, filepath: str = PLOT_FILE) -> None:
    fig, (map_ax, score_ax, comm_ax) = plt.subplots(1, 3, figsize=(20, 6))
    palette = {0: "whitesmoke", 1: "#555555", 3: "lightblue", 4: "lightgreen"}

    for y, row in enumerate(world.grid):
        for x, cell in enumerate(row):
            map_ax.add_patch(plt.Rectangle((x, y), 1, 1,
                                           facecolor=palette[cell], edgecolor="black"))
    map_ax.text(2.5, 2.5, "B", ha="center", va="center", fontsize=20,
                weight="bold", color="blue")
    map_ax.text(4.5, 3.5, "S", ha="center", va="center", fontsize=20,
                weight="bold", color="green")

    for agent, color in zip(world.agents, COLORS):
        xs = [p[1] + 0.5 for p in agent.trajectory]
        ys = [p[0] + 0.5 for p in agent.trajectory]
        map_ax.plot(xs, ys, marker="o", color=color, linewidth=2.5,
                    alpha=0.85, label=f"Agent {agent.id}")
        map_ax.scatter(xs[0], ys[0], marker="o", s=200, color=color,
                       edgecolor="black", linewidth=2, zorder=10)
        map_ax.scatter(xs[-1], ys[-1], marker="*", s=250, color=color,
                       edgecolor="black", linewidth=2, zorder=10)

    map_ax.set(xlim=(0, 5), ylim=(5, 0), xticks=range(6), yticks=range(6),
               title="Trajectoires")
    map_ax.set_aspect("equal")
    map_ax.grid(alpha=0.3)
    map_ax.legend(loc="upper right", fontsize=8)

    for agent, color in zip(world.agents, COLORS):
        entries = [e for e in world.history if e["agent"] == agent.id]
        steps = [0] + [e["step"] for e in entries]
        scores = [0] + [e["score"] for e in entries]
        score_ax.plot(steps, scores, marker="o", color=color,
                      label=f"Agent {agent.id}")
    score_ax.set(title="Évolution des scores", xlabel="Step", ylabel="Score")
    score_ax.grid(alpha=0.3)
    score_ax.legend(loc="upper left", fontsize=8)

    n = len(world.agents)
    matrix = [[0] * n for _ in range(n)]
    for (s, r), c in world.communication_matrix.items():
        matrix[s][r] = c
    comm_ax.imshow(matrix, cmap="YlOrRd", vmin=0)
    for i in range(n):
        for j in range(n):
            comm_ax.text(j, i, str(matrix[i][j]),
                         ha="center", va="center", fontsize=10)
    comm_ax.set_xticks(range(n))
    comm_ax.set_yticks(range(n))
    comm_ax.set_xticklabels([f"A{a.id}" for a in world.agents])
    comm_ax.set_yticklabels([f"A{a.id}" for a in world.agents])
    comm_ax.set(title="Matrice des messages",
                xlabel="Destinataire", ylabel="Émetteur")

    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


def summarize(world: MultiAgentGridWorld) -> None:
    logging.info("═══ RÉSUMÉ ═══")
    logging.info("Steps totaux            : %d", world.step_n)
    logging.info("Scores                  : %s", {a.id: a.score for a in world.agents})
    logging.info("Messages livrés         : %d", world.metrics["messages_delivered"])
    logging.info("Messages supprimés      : %d", world.metrics["messages_suppressed"])
    logging.info("Landmarks propagés      : %d", world.metrics["landmarks_propagated"])
    logging.info("Overrides (RAG+conflit) : %d", world.metrics["action_overrides"])
    logging.info("Fallbacks (action None) : %d", world.metrics["action_fallbacks"])
    logging.info("Matrice communication   : %s", dict(world.communication_matrix))
    logging.info("═══ FIN ═══")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--same-start", action="store_true",
                   help="Force 2 agents à [1,1]")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    preflight_check()

    starts = STARTS_SAME if args.same_start else STARTS_DEFAULT
    logging.info("Configuration : %s",
                 "2 agents SAME START [1,1]" if args.same_start else "5 agents dispersés")

    client = OllamaClient(base_url=OLLAMA_URL, model=MODEL,
                          temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.0")),
                          max_tokens=int(os.getenv("OLLAMA_NUM_PREDICT", "250")),
                          timeout_seconds=120)
    agents = [GridAgent(i, pos, client) for i, pos in enumerate(starts)]
    world = MultiAgentGridWorld(agents)

    completed = False
    for _ in range(30):
        logging.info("========== STEP %02d ==========", world.step_n + 1)
        if world.step():
            logging.info("🎉 TOUS les agents ont atteint la sortie au step %d.",
                         world.step_n)
            completed = True
            break

    if not completed:
        pending = [a.id for a in world.agents if not a.reached_exit]
        logging.warning("⏱️ 30 steps atteints sans que tous soient sortis. "
                        "Agents restants : %s", pending)

    summarize(world)

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        for e in world.history:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    plot_multi(world)
    logging.info("Journal   : %s", LOG_FILE)
    logging.info("Graphique : %s", PLOT_FILE)


if __name__ == "__main__":
    main()