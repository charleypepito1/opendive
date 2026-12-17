# OpenDive Turbo Browser Bridge (Manifest V3)

Optional local-only browser companion for **Chrome, Edge, Brave, and Arc** that lets OpenDive control your real logged-in browser tabs in **< 400 ms with zero screenshots**.

- **Privacy:** Connects strictly to `ws://127.0.0.1:18766/browser` on your own machine. Zero cloud telemetry, zero external hosts.
- **Safety:** OpenDive's daemon still enforces its sensitive-site Blindfold (banking, password managers, Incognito/InPrivate) and RED destructive confirmation gates before sending any DOM command.

## Install (10 seconds)
1. Open `chrome://extensions` (or `edge://extensions` / `brave://extensions`).
2. Turn on **Developer mode** (top right).
3. Click **Load unpacked** and select this folder: `apps/browser-extension`.
4. Launch OpenDive — the bridge connects automatically.
