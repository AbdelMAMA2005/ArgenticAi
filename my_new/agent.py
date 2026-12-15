"""ReAct agent for a discrete grid with local RAG memory."""
from __future__ import annotations

import logging
import re
import threading
import time
from typing import Dict, List, Optional, Tuple

import requests
from groq import Groq

logger = logging.getLogger(__name__)
_GROQ_CALL_LOCK = threading.Lock()
_LAST_GROQ_CALL = 0.0

GRID_SIZE = 9
MAX_RAG_PER_POS = 6
MAX_RECENT_STEPS = 3
MAX_PERSONAL_MEMORY = 4

CELL_BUOY = 3
CELL_EXIT = 4
LANDMARK_CELLS = (CELL_BUOY, CELL_EXIT)

REACT_SYSTEM_PROMPT = (
    "Grid size and map are given in the user message: # wall, . free, B buoy, S exit, ? unknown. "
    "Current facts override history; if B is TAKEN, target S only. "
    "Order: personal RAG → team facts → think → act. "
    "Output exactly 3 lines: Thought / Share / Action."
)

ACTION_ALIASES = {
    "UP": "UP", "DOWN": "DOWN", "LEFT": "LEFT",
    "RIGHT": "RIGHT", "STAY": "STAY",
}

REACT_EXAMPLES = ""


class GroqClient:
    def __init__(self, api_key, model, temperature=0.0, max_tokens=600,
                 timeout_seconds=5, min_interval_seconds=2.0):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max(200, max_tokens)
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self.client = Groq(api_key=api_key, timeout=float(timeout_seconds))

    def generate(self, prompt: str) -> str:
        logger.debug("PROMPT:\n%s", prompt)
        global _LAST_GROQ_CALL
        with _GROQ_CALL_LOCK:
            elapsed = time.monotonic() - _LAST_GROQ_CALL
            if elapsed < self.min_interval_seconds:
                time.sleep(self.min_interval_seconds - elapsed)
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": REACT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_completion_tokens=self.max_tokens,
                reasoning_effort="low",
                include_reasoning=False,
                stop=["\n\nObservation:", "\nObservation:", "\n==="],
            )
            _LAST_GROQ_CALL = time.monotonic()
        choice = response.choices[0]
        text = (choice.message.content or "").strip()
        if not text:
            logger.warning("Groq returned empty content (finish_reason=%s, tokens=%s).",
                           choice.finish_reason, getattr(response, "usage", None))
        logger.debug("RAW RESPONSE:\n%s", text)
        return text


class OllamaClient:
    def __init__(self, base_url="http://127.0.0.1:11434", model="llama3.2:3b",
                 temperature=0.0, max_tokens=600, timeout_seconds=120):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max(200, max_tokens)
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str) -> str:
        logger.debug("PROMPT:\n%s", prompt)
        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": REACT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                    "stop": ["\n\nObservation:", "\nObservation:", "\n==="],
                },
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        text = response.json().get("message", {}).get("content", "").strip()
        if not text:
            logger.warning("Ollama returned empty content for model '%s'.", self.model)
        logger.debug("RAW RESPONSE:\n%s", text)
        return text


# ─── Parsing ──────────────────────────────────────────────────────────────

def parse_thought(text: str) -> str:
    m = re.search(r"Thought\s*:\s*(.*?)(?=\n\s*(?:Share|Action)\s*:|$)",
                  text, re.I | re.S)
    return m.group(1).strip() if m else ""


def parse_share(text: str) -> Optional[int]:
    m = re.search(r"Share\s*:\s*(\d+|NONE)", text, re.I)
    if not m:
        return None
    val = m.group(1).upper()
    if val == "NONE":
        return None
    n = int(val)
    return None if n == 0 else n


def parse_action(text: str) -> Optional[str]:
    """Return UP/DOWN/LEFT/RIGHT/STAY.

    Only inspect the 'Action:' line, never Thought or Share, so a direction
    mentioned in the thought cannot be parsed as the chosen action.
    """
    m = re.search(r"Action\s*:\s*(.+)", text, re.I)
    if not m:
        return None
    action_line = m.group(1).strip()

    first = re.match(r"([A-Za-z]+)", action_line)
    if first:
        raw = first.group(1).upper()
        if raw in ACTION_ALIASES:
            return ACTION_ALIASES[raw]

    word = re.search(
        r"\b(UP|DOWN|LEFT|RIGHT|STAY)\b",
        action_line, re.I,
    )
    if word:
        return ACTION_ALIASES.get(word.group(1).upper())
    return None


# ─── Agent ────────────────────────────────────────────────────────────────

class GridAgent:
    def __init__(self, agent_id, pos, llm_client, comm_radius=2):
        self.id = agent_id
        self.pos = list(pos)
        self.llm_client = llm_client
        self.comm_radius = comm_radius
        self.score = 0
        self.trajectory: List[List[int]] = [list(pos)]
        self.rag_memory: List[dict] = []
        self.known_map: Dict[Tuple[int, int], int] = {}
        self.known_map_sources: Dict[Tuple[int, int], Optional[int]] = {}
        self.last_observation: Dict[Tuple[int, int], int] = {}
        self.known_agents: Dict[int, Tuple[int, int]] = {}
        self.inbox: List[dict] = []
        self.recent_steps: List[dict] = []
        self.reached_exit = False
        self.stay_streak = 0

    def observe(self, world) -> None:
            y, x = self.pos
            height = len(world.grid)
            width = len(world.grid[0]) if height > 0 else 0
            self.last_observation = {}
            for row in range(max(0, y - 1), min(height, y + 2)):
                for col in range(max(0, x - 1), min(width, x + 2)):
                    cell = world.grid[row][col]
                    self.known_map[(row, col)] = cell
                    self.known_map_sources[(row, col)] = None
                    self.last_observation[(row, col)] = cell
            for other in world.agents:
                if other.id == self.id:
                    continue
                if abs(other.pos[0] - y) <= 1 and abs(other.pos[1] - x) <= 1:
                    self.known_agents[other.id] = tuple(other.pos)

    def record_experience(self, action, result, state=None) -> None:
        state = state if state is not None else tuple(self.pos)
        self.rag_memory.append({"state": state, "action": action, "result": result})
        same = [m for m in self.rag_memory if m["state"] == state]
        if len(same) > MAX_RAG_PER_POS:
            self.rag_memory.remove(same[0])

    def failed_actions_at(self) -> set:
        position = tuple(self.pos)
        return {
            m["action"] for m in self.rag_memory
            if m["state"] == position and "Wall hit" in m["result"]
        }

    def available_moves(self, world=None) -> List[str]:
        """Return legal moves from the current position."""
        y, x = self.pos
        height = len(world.grid) if world is not None else GRID_SIZE
        width = len(world.grid[0]) if (world is not None and world.grid) else GRID_SIZE
        directions = {"UP": (-1, 0), "DOWN": (1, 0),
                      "LEFT": (0, -1), "RIGHT": (0, 1)}
        failed = self.failed_actions_at()
        moves: List[str] = []
        for action, (dy, dx) in directions.items():
            ty, tx = y + dy, x + dx
            if not (0 <= ty < height and 0 <= tx < width):
                continue
            if self.known_map.get((ty, tx)) == 1:
                continue
            if action in failed:
                continue
            moves.append(action)
        return moves

    def sanitize_action(self, action: Optional[str], world=None) -> str:
        """Ensure the action is legal."""
        legal = self.available_moves(world)
        if action in legal:
            return action
        if action == "STAY":
            return "STAY"
        logger.info("Invalid action '%s' at %s → STAY (available: %s)",
                    action, self.pos, legal)
        return "STAY"



    def rag_context(self) -> str:
        experiences = [m for m in self.rag_memory if m["state"] == tuple(self.pos)]
        if not experiences:
            return "(no experience here — first visit)"
        by_action: Dict[str, List[dict]] = {}
        for item in experiences:
            by_action.setdefault(item["action"], []).append(item)
        recent = sorted(by_action.items(),
                        key=lambda kv: experiences.index(kv[1][-1]),
                        reverse=True)[:4]
        lines = []
        for action, items in recent:
            last = items[-1]
            count_str = f" (x{len(items)})" if len(items) > 1 else ""
            lines.append(f"- '{action}'{count_str} ➔ {last['result']}")
        return "\n".join(lines)

    def retrieve_personal_memory(self) -> str:
        """Retrieve relevant personal RAG entries before each decision."""
        position = tuple(self.pos)
        local = [entry for entry in self.rag_memory if entry["state"] == position]
        candidates = local if local else self.rag_memory[-2:]
        # Repeatedly retrieving identical transitions wastes prompt tokens and
        # makes a successful oscillation look like useful advice.
        unique = {}
        for entry in candidates:
            key = (tuple(entry["state"]), entry["action"], entry["result"])
            if key not in unique:
                unique[key] = {**entry, "count": 0}
            unique[key]["count"] += 1
        selected = list(unique.values())[-MAX_PERSONAL_MEMORY:]
        if not selected:
            return "none (first visit)"
        lines = []
        for entry in selected:
            repeated = f" x{entry['count']}" if entry["count"] > 1 else ""
            lines.append(
                f"({entry['state'][1]},{entry['state'][0]}) {entry['action']}{repeated}"
                f" -> {entry['result'][:80]}"
            )
        return " | ".join(lines)

    def recent_loop_context(self) -> str:
        """Describe a repeated two-cell oscillation without overriding the LLM."""
        trail = [tuple(pos) for pos in self.trajectory[-4:]]
        if (len(trail) == 4 and trail[0] == trail[2]
                and trail[1] == trail[3] and trail[0] != trail[1]):
            a, b = trail[0], trail[1]
            return (
                f"LOOP DETECTED: repeated between (X={a[1]},Y={a[0]}) and "
                f"(X={b[1]},Y={b[0]}). Break the loop; do not return to "
                f"(X={a[1]},Y={a[0]}). Choose another available move toward the goal."
            )
        return "none"

    def record_trace(self, thought, share, action, observation) -> None:
        if action is None or action == "DONE":
            return
        self.recent_steps.append({
            "thought": thought,
            "share": 0 if share is None else share,
            "action": action,
            "observation": observation,
        })
        if len(self.recent_steps) > MAX_RECENT_STEPS:
            self.recent_steps.pop(0)

    def _format_trace(self) -> str:
        if not self.recent_steps:
            return "(no previous cycle — first turn)"
        blocks = []
        for s in self.recent_steps:
            blocks.append(
                f"Thought: {s['thought']}\n"
                f"Share: {s['share']}\n"
                f"Action: {s['action']}\n"
                f"Observation: {s['observation']}"
            )
        return "\n\n".join(blocks)

    def ordered_landmarks(self, world=None) -> List[Tuple[Tuple[int, int], int]]:
        return sorted(
            ((pos, cell) for pos, cell in self.known_map.items()
             if cell in LANDMARK_CELLS
             and not (cell == CELL_BUOY and world and pos in world.collected)),
            key=lambda pc: (
                abs(pc[0][0] - self.pos[0]) + abs(pc[0][1] - self.pos[1]),
                pc[0],
            ),
        )

    def _landmark_menu(self) -> str:
        landmarks = self.ordered_landmarks()
        lines = ["  0 = None (share nothing)"]
        for i, (pos, cell) in enumerate(landmarks, 1):
            kind = "Buoy" if cell == CELL_BUOY else "Exit"
            lines.append(f"  {i} = {kind} at (X={pos[1]}, Y={pos[0]})")
        return "\n".join(lines)
    
    def _format_map(self, world=None) -> str:
        glyphs = {1: "#", 0: ".", 3: "B", 4: "S"}
        height = len(world.grid) if world is not None else GRID_SIZE
        width = len(world.grid[0]) if (world is not None and world.grid) else GRID_SIZE
        rows = []
        for y in range(height):
            cells = []
            for x in range(width):
                if self.pos == [y, x]:
                    cells.append("A")
                    continue
                known = self.known_map.get((y, x))
                if known == CELL_BUOY and world and (y, x) in world.collected:
                    known = 0
                cells.append("?" if known is None else glyphs.get(known, "?"))
            rows.append(" ".join(cells))
        return "\n".join(rows)

    def map_source_summary(self) -> str:
        """Describe which currently known cells came from another source."""
        shared = []
        for (y, x), source in sorted(self.known_map_sources.items()):
            if source is None:
                continue
            owner = "ENV" if source < 0 else f"A{source}"
            shared.append(f"({x},{y})←{owner}")
        return ", ".join(shared) if shared else "none"

    def build_prompt(self, world, step: int) -> str:
        y, x = self.pos
        height = len(world.grid) if world is not None else GRID_SIZE
        width = len(world.grid[0]) if (world is not None and world.grid) else GRID_SIZE
        buoy_taken = bool(getattr(world, "collected", set()))
        goal = ("B TAKEN -> remaining goal: S" if buoy_taken
                else "Goal: B, then S")

        moves = self.available_moves(world)
        inbox = " | ".join(
            f"{'ENV' if m['from'] == -1 else 'A' + str(m['from'])}:{m['content']}"
            for m in self.inbox[-2:]
        ) or "none"
        team_memory = world.collective_memory_context(self) if world else "none"
        lm = "; ".join(
            f"{i}={'B' if c == CELL_BUOY else 'S'}@({p[1]},{p[0]})"
            for i, (p, c) in enumerate(self.ordered_landmarks(world), 1)
        ) or "none"
        personal_memory = self.retrieve_personal_memory()
        loop_warning = self.recent_loop_context()

        return (
            f"A{self.id} grid={height}x{width} t{step} pos=({x},{y}) score={self.score}; goal={goal}\n"
            f"1 RAG: {personal_memory}\n"
            f"2 TEAM: {team_memory}; msgs={inbox}\n"
            f"Loop check: {loop_warning}\n"
            f"Map (A you,# wall,.free,B buoy,S exit,? unknown):\n{self._format_map(world)}\n"
            f"Share index (0=none): {lm}\n"
            f"Moves: {','.join(moves) if moves else 'STAY'}\n"
            f"STAY streak={self.stay_streak}.\n"
            "3 THINK from RAG, team facts, and map; avoid failed moves and break detected loops.\n"
            "4 ACT: choose a move and Share index. Reply exactly:\n"
            "Thought: <short reason>\n"
            "Share: <0 or index>\n"
            "Action: <UP|DOWN|LEFT|RIGHT|STAY>"
        )
