# caselaw-mcp

A **Model Context Protocol** server that exposes the `legal-rag-pro` retrieval system to any MCP client (Claude Desktop, Claude Code, Cursor, Zed, custom agents).

Lets Claude search U.S. case law, produce cited answers, and audit its own faithfulness — without leaving the chat.

## Tools

| Tool | What it does |
|---|---|
| `search_caselaw(query, k=5, rerank=True)` | Hybrid BM25 + dense + cross-encoder rerank. Returns ranked passages with scores. |
| `ask_caselaw(question, k=5)` | Full RAG pipeline: query rewriting → retrieval → cited answer → per-claim faithfulness verdict. |
| `rewrite_legal_query(query)` | Converts lay language into doctrinal vocabulary + BM25 expansion terms. |

## Resource

| URI | What it returns |
|---|---|
| `caselaw://chunk/{chunk_id}` | The full passage + metadata for a chunk id (useful for following a citation from an answer). |

## Prompt

| Name | What it does |
|---|---|
| `legal_research(question)` | A system prompt that tells the client how to chain the tools effectively. |

## Install

```bash
# From the legal-rag-pro repo root
cd mcp
pip install -e .         # installs caselaw-mcp + pulls legalrag from ../

# Make sure indices exist (see ../README.md)
ls ../data/indices/      # should show bm25.pkl and dense/

# Verify it boots
caselaw-mcp --help
```

## Use with Claude Desktop

1. Open (or create) `~/Library/Application Support/Claude/claude_desktop_config.json` on macOS (or `%APPDATA%/Claude/claude_desktop_config.json` on Windows).
2. Add the `caselaw` block from `claude_desktop_config.example.json` — replace `/ABSOLUTE/PATH/...` with the real path and drop your free Groq key.
3. Restart Claude Desktop. The hammer icon in the input bar should show `caselaw` with 3 tools.
4. Try: *"Use the caselaw tools to find the standard for qualified immunity."*

## Use with Claude Code / Cursor / other MCP clients

Any client that supports MCP STDIO will work. Point its server config at `caselaw-mcp` (after `pip install -e .` puts the script on PATH).

## Use with `mcp dev` (debugging)

The official MCP SDK ships an inspector:

```bash
mcp dev caselaw_mcp/server.py
```

This opens a web UI where you can call each tool, inspect schemas, and follow the resource template — great for verifying tool descriptions before shipping to Claude Desktop.

## Why this design

- **Lazy model loading.** STDIO handshake completes in milliseconds; the ~10s torch/sentence-transformers load only happens on the first tool call, then is cached for the rest of the session.
- **Structured tool returns.** Tools return dicts with named fields, not free-form prose. Claude composes them with other tools more reliably this way.
- **Optional reranker flag.** `search_caselaw` exposes `rerank=False` so a calling agent that's already running a cheap recall sweep can skip the cross-encoder cost.
- **Resource for chunk hydration.** Citations in an answer reference `chunk_id` — the resource lets a client fetch the full passage behind a citation without burning a tool call.
- **Prompt template.** Encodes the "always check faithfulness, re-query if low" workflow so the client doesn't have to rediscover it.

## What this isn't

- Not a hosted/remote MCP server. Runs locally over STDIO; for remote use you'd need to wrap the SSE transport behind auth.
- Not a multi-tenant service — single-process, single-corpus.
- Not safety-audited for production legal advice. It's a portfolio retrieval demo.
