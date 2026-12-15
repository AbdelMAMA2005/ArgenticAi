"""Grid environment and multi-agent orchestration."""
from __future__ import annotations

import logging
import random
from typing import Dict, List, Optional, Set, Tuple

from agent import GridAgent, parse_action, parse_share, parse_thought
from live_server import publish_event

logger = logging.getLogger(__name__)

# Légende : 0 = sol libre, 1 = mur, 3 = Buoy (ressource), 4 = Exit (sortie)
MAZE_PRESETS: Dict[str, List[List[int]]] = {
    "simple_5x5": [
        [1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 3, 0, 1],
        [1, 0, 0, 0, 4],
        [1, 1, 1, 1, 1],
    ],
    "labyrinth_9x9": [
        [1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1, 0, 3, 0, 1],
        [1, 0, 1, 0, 1, 0, 1, 0, 1],
        [1, 0, 1, 0, 0, 0, 1, 0, 1],
        [1, 0, 1, 1, 1, 0, 1, 0, 1],
        [1, 0, 0, 0, 1, 0, 0, 0, 1],
        [1, 1, 1, 0, 1, 1, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 4],
        [1, 1, 1, 1, 1, 1, 1, 1, 1],
    ],
    "winding_11x11": [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1, 0, 0, 0, 1, 3, 1],
        [1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
        [1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1],
        [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1],
        [1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
        [1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1],
        [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 4],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ],
}


def generate_maze(
    rows: int = 9,
    cols: int = 9,
    buoy_pos: Tuple[int, int] = (1, 7),
    exit_pos: Tuple[int, int] = (7, 7),
    seed: Optional[int] = None,
) -> List[List[int]]:
    """Génère un labyrinthe aléatoire (dimensions impaires >= 5 recommandées)."""
    rng = random.Random(seed)
    rows = max(5, rows if rows % 2 == 1 else rows + 1)
    cols = max(5, cols if cols % 2 == 1 else cols + 1)

    grid = [[1 for _ in range(cols)] for _ in range(rows)]
    start = (1, 1)
    grid[start[0]][start[1]] = 0
    stack = [start]

    while stack:
        cy, cx = stack[-1]
        voisins = []
        for dy, dx in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            ny, nx = cy + dy, cx + dx
            if 1 <= ny < rows - 1 and 1 <= nx < cols - 1 and grid[ny][nx] == 1:
                voisins.append((ny, nx, cy + dy // 2, cx + dx // 2))
        if voisins:
            ny, nx, wy, wx = rng.choice(voisins)
            grid[wy][wx] = 0
            grid[ny][nx] = 0
            stack.append((ny, nx))
        else:
            stack.pop()

    # Quelques ouvertures supplémentaires pour créer des boucles et choix tactiques
    for _ in range((rows * cols) // 14):
        ry = rng.randrange(1, rows - 1)
        rx = rng.randrange(1, cols - 1)
        if grid[ry][rx] == 1:
            grid[ry][rx] = 0

    by, bx = min(buoy_pos[0], rows - 2), min(buoy_pos[1], cols - 2)
    ey, ex = min(exit_pos[0], rows - 2), min(exit_pos[1], cols - 2)
    grid[start[0]][start[1]] = 0
    grid[by][bx] = 3
    grid[ey][ex] = 4
    return grid


class MultiAgentGridWorld:
    def __init__(
        self,
        agents: List[GridAgent],
        maze_preset: str = "labyrinth_9x9",
        grid: Optional[List[List[int]]] = None,
    ):
        if grid is not None:
            self.grid = [row[:] for row in grid]
        else:
            preset = MAZE_PRESETS.get(maze_preset, MAZE_PRESETS["labyrinth_9x9"])
            self.grid = [row[:] for row in preset]

        self.grid_initial = [row[:] for row in self.grid]
        self.height = len(self.grid)
        self.width = len(self.grid[0]) if self.height > 0 else 0

        self.agents = agents
        self.collected: Set[Tuple[int, int]] = set()
        self.step_n = 0
        self.history: List[dict] = []
        self.collective_memory: List[dict] = []
        self.collective_landmarks: Dict[Tuple[int, int], dict] = {}
        self.collective_map: Dict[Tuple[int, int], dict] = {}
        self.discovered_landmarks: Dict[Tuple[Tuple[int, int], int], int] = {}
        self.step_memory_updates: List[dict] = []
        self.last_message_per_agent: Dict[int, str] = {}
        self.communication_matrix: Dict[Tuple[int, int], int] = {}
        self.step_deliveries: Dict[int, List[int]] = {}
        self.metrics = {
            "messages_delivered": 0,
            "messages_suppressed": 0,
            "action_overrides": 0,
            "action_fallbacks": 0,
        }

        found_exit = next(
            ((r, c) for r, row in enumerate(self.grid) for c, val in enumerate(row) if val == 4),
            (self.height - 2, self.width - 1),
        )
        self.exit_pos = found_exit

    # ─── Utilities ────────────────────────────────────────────────────────

    def collective_memory_context(self, agent: GridAgent, limit: int = 4) -> str:
        """Return the latest shared facts with their source and status."""
        landmark_facts = sorted(self.collective_landmarks.values(),
                                key=lambda fact: fact["step"], reverse=True)[:limit]
        map_facts = sorted(
            (fact for pos, fact in self.collective_map.items()
             if fact["agent"] != agent.id and fact["cell"] in (0, 1)
             and agent.known_map.get(pos) == fact["cell"]),
            key=lambda fact: fact["step"], reverse=True,
        )[:2]
        if not landmark_facts and not map_facts:
            return "none"
        lines = []
        for fact in reversed(landmark_facts):
            x, y = fact["pos"][1], fact["pos"][0]
            label = fact["landmark"]
            if fact["status"] == "collected":
                lines.append(f"{label} TAKEN by A{fact['agent']}@({x},{y}) t{fact['step']}")
            else:
                lines.append(f"A{fact['agent']} found {label}@({x},{y}) t{fact['step']}")
        glyphs = {0: ".", 1: "#"}
        for fact in reversed(map_facts):
            x, y = fact["pos"][1], fact["pos"][0]
            lines.append(f"A{fact['agent']} mapped {glyphs[fact['cell']]}@({x},{y}) t{fact['step']}")
        return " | ".join(lines)

    def _send_notice(self, sender_id: int, receiver: GridAgent,
                     pos: Tuple[int, int], content: str) -> None:
        """Deliver one fact to an agent and publish it to the live dashboard."""
        if any(message.get("from") == sender_id
               and tuple(message.get("pos", ())) == pos
               and message.get("content") == content
               for message in receiver.inbox):
            return
        receiver.inbox.append({
            "from": sender_id, "pos": pos,
            "content": content, "step": self.step_n,
        })
        if sender_id >= 0:
            key = (sender_id, receiver.id)
            self.communication_matrix[key] = self.communication_matrix.get(key, 0) + 1
            self.step_deliveries.setdefault(sender_id, []).append(receiver.id)
            sender = next((agent for agent in self.agents if agent.id == sender_id), None)
            if sender is not None:
                receiver.known_agents[sender_id] = tuple(sender.pos)
        self.metrics["messages_delivered"] += 1
        logger.info('Step %d | MEMORY: Agent %s → Agent %d: "%s"',
                    self.step_n, sender_id if sender_id >= 0 else "ENV",
                    receiver.id, content)
        publish_event({
            "type": "message", "step": self.step_n,
            "agent": sender_id, "recipient": receiver.id,
            "pos": list(pos), "message": content,
        })

    def _record_discoveries(self, agent: GridAgent) -> None:
        """Save newly observed B/S landmarks and alert every other agent."""
        for pos, cell in sorted(agent.last_observation.items()):
            if cell not in (3, 4):
                continue
            key = (pos, cell)
            if key in self.discovered_landmarks:
                continue
            self.discovered_landmarks[key] = agent.id
            label = "B" if cell == 3 else "S"
            fact = {
                "kind": "landmark_found", "landmark": label,
                "status": "available", "agent": agent.id,
                "pos": list(pos), "step": self.step_n,
            }
            self.collective_memory.append(fact)
            self.collective_landmarks[pos] = fact
            self.step_memory_updates.append(fact)
            message_label = "Buoy" if cell == 3 else "Exit"
            message = f"{message_label} at (X={pos[1]}, Y={pos[0]})"
            for receiver in self.agents:
                if receiver is not agent:
                    self._send_notice(agent.id, receiver, pos, message)
            self.last_message_per_agent[agent.id] = message
            logger.info("Step %d | MEMORY: Agent %d discovered %s at %s",
                        self.step_n, agent.id, label, pos)

    def _record_observed_map(self, agent: GridAgent) -> None:
        """Share only cells this agent directly observed, never unseen cells."""
        glyphs = {0: ".", 1: "#", 3: "B", 4: "S"}
        for pos, cell in sorted(agent.last_observation.items()):
            previous = self.collective_map.get(pos)
            if previous and previous["cell"] == cell:
                continue
            fact = {
                "kind": "map_cell", "cell": cell, "agent": agent.id,
                "pos": list(pos), "step": self.step_n,
            }
            self.collective_map[pos] = fact
            self.collective_memory.append(fact)
            self.step_memory_updates.append(fact)
            for receiver in self.agents:
                if receiver is agent or receiver.known_map.get(pos) == cell:
                    continue
                receiver.known_map[pos] = cell
                receiver.known_map_sources[pos] = agent.id
                if cell not in (3, 4):
                    x, y = pos[1], pos[0]
                    self._send_notice(
                        agent.id, receiver, pos,
                        f"Map cell {glyphs[cell]} at (X={x}, Y={y}).",
                    )
            logger.info("Step %d | MEMORY: Agent %d mapped %s at %s",
                        self.step_n, agent.id, glyphs[cell], pos)

    def _record_buoy_collection(self, agent: GridAgent,
                                pos: Tuple[int, int]) -> None:
        """Update collective state and broadcast the completed objective."""
        fact = {
            "kind": "buoy_collected", "landmark": "B",
            "status": "collected", "agent": agent.id,
            "pos": list(pos), "step": self.step_n,
        }
        self.collective_memory.append(fact)
        self.collective_landmarks[pos] = fact
        self.step_memory_updates.append(fact)
        map_fact = {
            "kind": "map_cell", "cell": 0, "agent": agent.id,
            "pos": list(pos), "step": self.step_n,
        }
        self.collective_map[pos] = map_fact
        self.collective_memory.append(map_fact)
        self.step_memory_updates.append(map_fact)
        for other in self.agents:
            other.known_map[pos] = 0
            other.known_map_sources[pos] = None if other is agent else -1
        message = f"B TAKEN by Agent {agent.id} at (X={pos[1]}, Y={pos[0]}). Do not search for it."
        for receiver in self.agents:
            if receiver is not agent:
                self._send_notice(-1, receiver, pos, message)

    def neighbors(self, agent: GridAgent) -> List[GridAgent]:
        return [
            o for o in self.agents
            if o is not agent
            # and max(abs(agent.pos[0] - o.pos[0]),
            #         abs(agent.pos[1] - o.pos[1])) <= agent.comm_radius
        ]

    # ─── Messaging and propagation ────────────────────────────────────────

    def compose_message(self, sender: GridAgent,
                        share_index: Optional[int]) -> str:
        if share_index is None:
            return ""
        landmarks = sender.ordered_landmarks(self)
        if share_index < 1 or share_index > len(landmarks):
            return ""
        pos, cell = landmarks[share_index - 1]
        label = "Buoy" if cell == 3 else "Exit"
        return f"{label} at (X={pos[1]}, Y={pos[0]})"

    def deliver(self, decisions: Dict[GridAgent, tuple]) -> None:
        for sender, (_, share_index, _) in decisions.items():
            content = self.compose_message(sender, share_index)
            if not content:
                continue
            if content == self.last_message_per_agent.get(sender.id):
                self.metrics["messages_suppressed"] += 1
                continue
            for receiver in self.neighbors(sender):
                if any(message.get("from") == sender.id
                       and message.get("content") == content
                       for message in receiver.inbox):
                    self.metrics["messages_suppressed"] += 1
                    continue
                sp = tuple(sender.pos)
                receiver.known_agents[sender.id] = sp
                receiver.inbox.append({
                    "from": sender.id, "pos": sp,
                    "content": content, "step": self.step_n,
                })
                k = (sender.id, receiver.id)
                self.communication_matrix[k] = self.communication_matrix.get(k, 0) + 1
                logger.info('Step %d | MESSAGE: Agent %d → Agent %d: "%s"',
                            self.step_n, sender.id, receiver.id, content)
                self.metrics["messages_delivered"] += 1
                self.step_deliveries.setdefault(sender.id, []).append(receiver.id)
            self.last_message_per_agent[sender.id] = content

    def _propagate_landmarks(self) -> None:
        for sender in self.agents:
            sender_landmarks = {
                pos: cell for pos, cell in sender.known_map.items()
                if cell in (3, 4)
                and not (cell == 3 and pos in self.collected)
            }
            if not sender_landmarks:
                continue
            for receiver in self.neighbors(sender):
                for position, cell in sender_landmarks.items():
                    if receiver.known_map.get(position) != cell:
                        receiver.known_map[position] = cell
                        label = "Buoy" if cell == 3 else "Exit"
                        logger.info(
                            "Step %d | LANDMARK: %s at %s, Agent %d → Agent %d",
                            self.step_n, label, position, sender.id, receiver.id)

    # ─── Action application ────────────────────────────────────────────────

    def apply(self, agent: GridAgent, action: str, thought: str) -> tuple:
        y, x = agent.pos
        if action == "STAY":
            agent.stay_streak += 1
            result = f"STAY: no move selected (consecutive STAY: {agent.stay_streak})."
            agent.record_experience("STAY", result)
            return result, 0, False

        agent.stay_streak = 0

        dy, dx = {"UP": (-1, 0), "DOWN": (1, 0),
                  "LEFT": (0, -1), "RIGHT": (0, 1)}[action]
        ny, nx = y + dy, x + dx

        if not (0 <= ny < self.height and 0 <= nx < self.width) or self.grid[ny][nx] == 1:
            result = f"Wall hit (cannot move {action}). I won't repeat this action."
            agent.record_experience(action, result, (y, x))
            return result, 0, False

        agent.pos = [ny, nx]
        agent.trajectory.append(list(agent.pos))
        cell = self.grid[ny][nx]
        reward, done = 0, False
        result = f"Move succeeded to (X={nx}, Y={ny})."

        if cell == 3 and (ny, nx) not in self.collected:
            self.collected.add((ny, nx))
            self.grid[ny][nx] = 0
            reward = 10
            result += " +10 pts (Buoy)!"
            self._record_buoy_collection(agent, (ny, nx))
            for other in self.agents:
                if other.known_map.get((ny, nx)) == 3:
                    other.known_map[(ny, nx)] = 0
        elif cell == 4 and not agent.reached_exit:
            reward = 100
            agent.reached_exit = True
            result += " +100 pts (Exit)!"
            done = True

        agent.score += reward
        agent.record_experience(action, result, (y, x))
        return result, reward, done

    # ─── Coordination ─────────────────────────────────────────────────────

    # ─── Main loop ────────────────────────────────────────────────────────
    def step(self) -> bool:
        self.step_n += 1
        self.step_deliveries = {}
        self.step_memory_updates = []

        # 2. Agents on the same cell see one another.
        for a in self.agents:
            for b in self.agents:
                if b is not a and b.pos == a.pos:
                    a.known_agents[b.id] = tuple(b.pos)

        # 3. Observe the world.
        for a in self.agents:
            a.observe(self)
        for a in self.agents:
            self._record_discoveries(a)
        for a in self.agents:
            self._record_observed_map(a)

        # Shared cells and landmarks are already merged into each known map.

        # 5. LLM decisions.
        decisions: Dict[GridAgent, tuple] = {}
        retrieved_memory: Dict[GridAgent, Tuple[str, str]] = {}
        for a in self.agents:
            if a.reached_exit:
                decisions[a] = ("Participation complete at the exit.", None, "DONE")
                continue
            personal_memory = a.retrieve_personal_memory()
            team_memory = self.collective_memory_context(a)
            retrieved_memory[a] = (personal_memory, team_memory)
            prompt = a.build_prompt(self, self.step_n)
            raw = a.llm_client.generate(prompt)
            thought = parse_thought(raw)
            share = parse_share(raw)
            parsed_action = parse_action(raw)

            # The code enforces legal actions.
            action = a.sanitize_action(parsed_action, self)
            if action != parsed_action:
                self.metrics["action_overrides"] += 1

            decisions[a] = (thought, share, action)
            publish_event({"type": "decision", "step": self.step_n, "agent": a.id,
                           "pos": list(a.pos), "thought": thought, "share": share,
                           "action": action, "raw": raw,
                           "parsed_action": parsed_action,
                           "personal_memory": personal_memory,
                           "collective_memory": team_memory,
                           "known_map": a._format_map(self),
                           "map_sources": a.map_source_summary(),
                           "prompt": prompt,
                           "score": a.score,
                           "stay_streak": a.stay_streak})

        # 6. If an action is unreadable, the agent stays still; JSONL keeps null.
        for agent, (thought, share, action) in list(decisions.items()):
            if action is None:
                if agent.reached_exit:
                    continue
                self.metrics["action_fallbacks"] += 1
                logger.warning("Step %d | Agent %d: unreadable action; agent stays still.",
                               self.step_n, agent.id)

        # 7. Deliver the message chosen by the model.
        self.deliver(decisions)

        # 9. Apply actions and record history.
        for agent, (thought, share, action) in decisions.items():
            message = self.compose_message(agent, share)
            pos_before = list(agent.pos)

            if agent.reached_exit:
                result, reward, done = "Participation already complete at the exit.", 0, True
            elif action is None:
                result, reward, done = "LLM response contained no readable action.", 0, False
            else:
                result, reward, done = self.apply(agent, action, thought)
            agent.record_trace(thought, share, action, result)

            self.history.append({
                "step": self.step_n, "agent": agent.id,
                "pos_before": pos_before, "pos": list(agent.pos),
                "action": action, "reward": reward, "score": agent.score,
                "thought": thought, "share": share,
                "message": message,
                "recipients": self.step_deliveries.get(agent.id, []),
                "reached_exit": agent.reached_exit,
                "result": result,
                "known_agents": {str(k): list(v) for k, v in agent.known_agents.items()},
                "inbox": [dict(message) for message in agent.inbox],
                "personal_memory": retrieved_memory.get(agent, ("none", "none"))[0],
                "collective_memory": retrieved_memory.get(agent, ("none", "none"))[1],
                "memory_updates": [dict(fact) for fact in self.step_memory_updates],
                "known_map": agent._format_map(self),
                "map_sources": agent.map_source_summary(),
                "stay_streak": agent.stay_streak,
            })
            publish_event({"type": "result", **self.history[-1]})
            logger.info("Step %d | agent %d | pos=%s action=%s reward=%d score=%d",
                        self.step_n, agent.id, agent.pos, action, reward, agent.score)

        # 10. Finish only when every agent has reached the exit.
        return all(a.reached_exit for a in self.agents)
