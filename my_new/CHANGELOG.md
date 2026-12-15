# Changelog

- Fix 1 — repeated moves into walls: failed moves are tracked by `GridAgent.failed_actions_at()` and deterministic overrides are applied in `world.step()`.
- Fix 2 — landmarks previously required an explicit message: B/S landmarks now propagate automatically between nearby agents in `world.deliver()`.
- Fix 3 — repeated identical messages: consecutive duplicates are suppressed per sender in `world.deliver()`.
- Fix 4 — RAG constraints were easy to miss: the prompt now orders the map, RAG, blocked moves, and communication clearly; sharing is requested only when useful and new.
- Fix 5 — agents lacked provenance for discovered landmarks: B/S discoveries and buoy collection are stored in shared team memory and automatically delivered to other agents. Each decision logs personal RAG and collective facts retrieved for the model.
