# Using OpenDive as an MCP Server

OpenDive includes a built-in, safety-gated **MCP server (`opendive mcp`)** so external coding and AI agents such as **Claude Code**, **Codex**, **Cursor**, and **Antigravity** can inspect and drive your desktop through OpenDive's OS Accessibility trees, Browser DOM bridge, Blindfold privacy guard, and RED approval gates.

## Safety Model

- **Detached dry-run by default:** When `opendive mcp` runs without `--gui-attached` (no visible OpenDive overlay and `2x Esc` kill switch attached), destructive or mutating actions degrade to safe dry-run previews instead of silently clicking your desktop.
- **Blindfold & Single-App Scope:** Password managers, banking tabs, and private/incognito windows are automatically scrubbed or blocked.
- **Bounded coordinates:** Raw `(x, y)` clicks in `opendive_act` must lie near recently observed element bounds from `opendive_observe`.

## Available MCP Tools

| Tool | Description |
| :--- | :--- |
| `opendive_observe` | Returns a pruned `#1..#N` AX / Browser DOM UI snapshot (`<= 1,500` tokens), honoring Blindfold and Single-App scope. |
| `opendive_run_task` | Runs a multi-step desktop or browser task through OpenDive's safety-gated daemon (Tier-0 shortcuts, Learn-Once `$0` replay, AX/DOM, streaming SSE vision). |
| `opendive_act` | Executes a single safety-gated `click`, `type`, `press`, `scroll`, or `navigate` step. |
| `opendive_point` | Renders a non-destructive visual reticle on OpenDive's click-through overlay canvas. |
| `opendive_decide` | Queries OpenDive's Tier-1 router (with offline heuristic fallback) for bounded intent and risk classification. |

## Client Configuration

### Claude Code / Cursor / Antigravity (`mcpServers` JSON)

Using the installed standalone macOS app (or `uv run opendive` from a source checkout):

```json
{
  "mcpServers": {
    "opendive": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/opendive", "opendive", "mcp"]
    }
  }
}
```

Pass `--gui-attached` only when OpenDive's overlay HUD and `2x Esc` emergency kill switch are running.

### Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.opendive]
command = "uv"
args = ["run", "--directory", "/path/to/opendive", "opendive", "mcp"]
```

### Loopback HTTP Mode (Bearer-Authenticated)

For local tools that prefer HTTP over stdio:

```bash
uv run opendive mcp --http --port 0
```

OpenDive binds strictly to `127.0.0.1`, generates a per-session random Bearer token, and prints the loopback URL + token to stdout.
