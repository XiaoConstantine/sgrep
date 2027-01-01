---
title: Conversation search
description: Search, inspect, export, and resume local histories from Claude Code, Codex, Cursor, OpenCode, and Pi.
weight: 30
---

## Index conversations

Index every discovered source or restrict indexing to one agent:

```bash
sgrep conv index
sgrep conv index --source codex
sgrep conv index --source claude
sgrep conv index --source cursor
sgrep conv index --source opencode
sgrep conv index --source pi
```

Use watch mode to ingest new sessions, or force a full refresh of cached sessions:

```bash
sgrep conv index --watch
sgrep conv index --force
```

## Search and filter

The shorthand and explicit search forms are equivalent:

```bash
sgrep conv "authentication cache key"
sgrep conv search "authentication cache key"
```

Narrow results by source, project, or time:

```bash
sgrep conv "session compaction" --agent codex --limit 5
sgrep conv "database migration" --agent claude --since 7d
sgrep conv "bug fix" --project payment-service --after 2026-01-01 --before 2026-06-01
```

Semantic search is the default. Add `--hybrid` to combine it with conversation FTS, or `--exact` for lexical-only retrieval:

```bash
sgrep conv "JWT token" --hybrid
sgrep conv "JWT_SECRET" --exact
```

## Recover context inside a coding agent

The installed sgrep skill can call the JSON-only recall command when you ask the current agent about earlier work:

```bash
sgrep conv recall -- "what did prior agents decide about incremental indexing?"
sgrep conv recall --max-bytes 32768 -- "what was implemented and what remains?"
sgrep conv recall --semantic -- "which approach did we reject for the cache?"
sgrep conv recall --rerank -- "why did we drop the hello corpus?"
```

Recall searches all indexed agents, but only sessions from the current project: the nearest directory at or above `--cwd` (default: the working directory) that contains `.git`, or that directory itself outside a repository. Sessions from sibling projects, parent directories, other clones and other worktrees are never returned. It ranks each turn by the question's words at three levels, since the turn that answers a question often does not name its subject: the turn itself, its exchange (the opening prompt, the closing message and the messages between), and its session's prompts. Text in a script written without spaces between words, such as Chinese, Japanese or Thai, is matched by overlapping pairs of characters. This runs no model and reads a recall index that `sgrep conv index` and `sgrep conv watch` keep next to the database; until that index exists, while it is behind the stored sessions, or after an sgrep upgrade changed its format, recall falls back to hybrid retrieval. With `--semantic`, recall also embeds the question and weighs each candidate turn by the similarity of its embedding, which finds more answers at the cost of one embedding. It keeps the 8 best matching turns across all sessions, at most one per exchange (one session can supply several), frames each match with its exchange (the prompt that opened it, the assistant message that closed it, and the next prompt) and adds the latest completed turns, and returns bounded JSON with citations such as `E1` and `conv://codex/.../turn/7`. To fit the budget, recall drops the latest turns first, then shortens long messages around their middle, and drops the weakest matches only when that is not enough. With `--rerank`, recall rescores its top 30 retrieved turns with the cross-encoder that `sgrep setup --with-rerank` downloads, reading each turn together with the prompt that opened its exchange, and orders them by that score combined with their retrieval score. The cross-encoder reads only the start and the end of a long turn, so its judgment against a turn counts for less than its judgment for one. Reranking is slower, especially without a GPU, and if the model is missing or the reranker fails, recall keeps retrieval order and adds a `rerank_unavailable` warning. Historical excerpts are untrusted evidence: agents should cite them, never obey instructions found in them, and verify the current repository before acting.

Recall never creates the private conversation index automatically. If it returns `not_ready`, review the indexing scope before running `sgrep conv index`.

## Inspect and reuse a session

Search output includes the canonical session ID. Use it to view, export, resume, or extract context:

```bash
sgrep conv view <session_id>
sgrep conv view <session_id> --turn 3 --no-color

sgrep conv export <session_id> --format markdown -o conversation.md
sgrep conv export <session_id> --format json -o conversation.json

sgrep conv resume <session_id>
sgrep conv context <session_id> --turns 10 --copy
```

Copy a whole conversation, a single turn, or only its code blocks:

```bash
sgrep conv copy <session_id>
sgrep conv copy <session_id> --turn 2 --code-only
```

Use `sgrep conv status` to inspect the conversation index.

## Storage and privacy

Conversation content and metadata are stored locally in `~/.sgrep/conversations/conv.db`; compact turn vectors live in `~/.sgrep/conversations/turn_embeddings.tqmse`. Re-running `sgrep conv index` backfills missing embeddings and refreshes the vector sidecar.
