# Copyright 2026 STARGA, Inc.
"""Agent-facing ergonomics, all behind ``v4.agent_ergonomics`` (default off).

One switch turns on the nine built parts of the roadmap entry
"Agent-facing ergonomics": MCP tool hints, retry-safe proposals, sighting
counts, review-after dates, ``memory://`` URIs with ``build_context``,
inline observation and relation syntax, the read-only terminal browser,
git-portable team sync and the read-only Markdown view. None of them
relaxes propose, review, apply: every write they make is a staged proposal
or a sidecar record, never a direct change to the governed store.
"""
