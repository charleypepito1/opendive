# OpenDive Turbo Browser Bridge (Manifest V3)

Optional local-only browser companion for **Chrome, Edge, Brave, and Arc** that lets OpenDive control your real logged-in browser tabs in **< 400 ms with zero screenshots**.

- **CSWSH & Local-Process Hardening:** Connects strictly to `ws://127.0.0.1:18766/browser` with a deterministic pinned Extension ID (`ceokckepdjjfebjegdeeiiellnejnnid`), strict `Origin` and `Host` verification, and a 256-bit per-install pairing token (`auth_hello` / `auth_ack`, WS close `4401` on mismatch).
- **Dual Blindfold Safety:** Both the extension (before touching any tab) and the daemon (on every reported tab URL and Incognito/InPrivate flag) enforce OpenDive's sensitive-site Blindfold and password-field redaction.

## Install & Pair (30 seconds)
1. Open `chrome://extensions` (or `edge://extensions` / `brave://extensions`).
2. Turn on **Developer mode** (top right).
3. Click **Load unpacked** and select this folder: `apps/browser-extension`.
   - Confirm the pinned Extension ID is `ceokckepdjjfebjegdeeiiellnejnnid`.
4. Launch OpenDive - it generates a `0600` pairing token at `~/.config/opendive/browser_bridge_token` (or `$OPENDIVE_CACHE_DIR/browser_bridge_token`).
5. Save that token into the extension service worker console once:
   ```js
   chrome.storage.local.set({ opendive_pairing_token: "<paste-token>" });
   ```
   The extension immediately authenticates via `auth_hello` and receives the daemon's authoritative Blindfold policy snapshot in `auth_ack`.
