# Multi-Agent RAG + ReAct Simulation

## Run

Install dependencies with `pip install -r ../requirements.txt`, then run `python run.py`. The browser opens the live dashboard at `http://127.0.0.1:8765`, where thoughts, actions, results, and messages appear as they are produced. The server listens on the local machine only. Groq is the default provider and uses `GROQ_API_KEY` and `GROQ_MODEL` from `my_new/.env` or the system environment. Output files are `multi_agent_trajectory.jsonl` and `multi_agent_trajectory.png`.

## Test the larger mazes

Choose a maze with `--maze`: `labyrinth_9x9` (default) or `winding_11x11`. Use `--agents` to control the number of model calls per step and `--steps` to set the run limit. For a two-agent trial with a longer horizon:

```powershell
python run.py --provider ollama --maze labyrinth_9x9 --agents 2 --steps 80
python run.py --provider ollama --maze winding_11x11 --agents 2 --steps 120
```

To try Groq, replace `--provider ollama` with `--provider groq`; Groq needs `GROQ_API_KEY` in `.env`. Use `--same-start` to place all selected agents at `[1,1]`. The run log records the selected maze, size, agent count, and model. Both the dashboard maps and position plot use the selected maze dimensions.

## Use Local Llama 3.2 3B

Install Ollama and the model once with `ollama pull llama3.2:3b`, then start Ollama. Run the baseline without an API key:

```powershell
python run.py --provider ollama --same-start
```

The default local model is `llama3.2:3b`. Set `OLLAMA_MODEL`, `OLLAMA_URL`, and `OLLAMA_TIMEOUT_SECONDS` to change the model, server, or request timeout. Use `--provider groq` for the cloud provider. Agents that have reached S are skipped by later LLM calls.

## Behavior

- Agents may share a cell; their movement is independent of other agents' positions.
- The buoy awards points only on its first collective collection; reaching S awards +100 to each agent that reaches it.
- The selected maze is preserved, including its buoy and exit. Unknown cells remain `?` until observed or learned through landmark sharing.
- Each decision retrieves the agent's own RAG experiences, then the collective memory and inbox, before the model reasons and acts. The dashboard shows both retrieved memory sources alongside the thought and action.
- The dashboard updates each agent's known map at every decision and result, and exposes the exact prompt sent to that model. It supports 5×5, 9×9, and 11×11 presets.
- Consecutive `STAY` actions are recorded for debugging but do not change the score.
- Discovering B or S adds a source- and step-stamped fact to collective memory and alerts every other agent. Collecting B updates the shared fact to `TAKEN` and sends a notice so no other agent keeps searching for it.
- Each agent also shares only the cells it directly observed (`#`, `.`, B, or S). Receivers merge those cells into their own partial map; unseen cells stay `?`.
- Model-selected shares and automatic discovery or map notices are delivered to every other agent.
- An invalid or missing action is logged and causes no movement.
- Starts are selected from free cells outside B and S, with fallback positions chosen from the selected maze.
- The prompt does not request detailed private reasoning; `Thought:` is a short decision note from the model.

## Implementation Notes

- RAG memory is private to each agent and stores both successful moves and collisions as `state`, `action`, and `result`.
- Each active agent makes at most one ReAct call per step; the message and action come from that response. No calls are made after an agent exits.
- Perception covers the local 3×3 neighborhood. Agents learn about other agents only when they receive a message.
- Messages share known landmarks, not the full map or private experiences.
- Coordinates use `[y][x]` indexing on the selected grid; place, ability, and traffic-light concepts are not used.
- The JSONL stores messages, results, and known agent positions to make cooperation auditable.
- The PNG shows trajectories and grid positions over time, using the Agg backend.
