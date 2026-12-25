# Security Policy

OpenDive is built on a single rule: **Code > Model**. Destructive-action approvals (RED), sensitive-app Blindfold, prompt-injection delimiters, safe CLI filtering, loopback IPC authentication, and hardware kill switches are enforced deterministically in Python and Rust code rather than left to model prompts.

## Supported Versions

| Version | Supported |
|---|---|
| `1.0.x` / `main` | Yes |
| Older development snapshots | No |

## Reporting a Vulnerability

If you find a security issue in OpenDive - including:

- Blindfold bypass (reading or capturing password managers, banking apps, or private/incognito tabs)
- RED approval bypass (sending messages/emails, deleting files, submitting payments, or running privileged commands without explicit user confirmation)
- Indirect prompt injection or unsafe tool execution in MCP / browser bridge / safe CLI
- Loopback WebSocket authentication or local privilege/process containment flaws
- Dependency license or model hash verification bypass

Please **do not open a public GitHub issue**. Report it privately using **GitHub Security Advisories** ("Security -> Advisories -> Report a vulnerability" on this repository).

Please include:
1. OS and OpenDive version / commit SHA
2. Minimal reproduction steps or proof-of-concept
3. Impact assessment and any suggested mitigation

## Architecture & Deep Threat Model

For the complete threat model, trust boundaries, Blindfold patterns, `@playwright/mcp --no-webmcp` and `ocu mcp` sandboxing, and hardware kill-switch invariants, read [docs/SECURITY.md](docs/SECURITY.md).
