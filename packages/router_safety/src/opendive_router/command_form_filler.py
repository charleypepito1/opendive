"""Tier-0 deterministic and Tier-1 local-first CommandForm slot-filler."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from pydantic import ValidationError
from rapidfuzz import fuzz

from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe, MacrosFile
from opendive_protocol.command_form import CommandAction, CommandForm, ExecutionMethod
from opendive_protocol.events import RiskTier
from opendive_router.discourse_triggers import strip_conversational_lead_in
from opendive_router.parametric_fastpath import (
    KNOWN_WEB_SITES,
    OPEN_DOMAIN_RE,
    OPEN_GLUED_SITE_RE,
    OPEN_SITE_RE,
    match_parametric,
)
from opendive_router.safety_gate import is_destructive_utterance
from opendive_router.tier0_fastpath import DICTATE_RE, match_tier0

_TRAILING_LOC_RE = re.compile(r"(?:[\s,]+(?:on\s+(?:my|the)\s+screen|sur\s+mon\s+[eé]cran|right\s+now|for\s+me|please|now|s['\u2019]?\s*il\s+(?:te|vous)\s+pla[i\u00ee]t|stp|svp))+\s*$", re.I)
_TRAILING_PUNCT_RE = re.compile(r"[.!?]+$")
_COMPOUND_MARKERS: tuple[str, ...] = (" and ", " then ", " et ", " puis ")
_CLOSE_OTHER_KEEP_RE = re.compile(r"^(?:close|ferme)\s+(?:all\s+(?:the\s+|other\s+)?|every\s+|tous\s+les\s+)(?:tabs?|onglets?)\s+(?:except(?:\s+for)?|but|sauf)\s+(?:the\s+)?(.+?)(?:\s+(?:tabs?|onglets?))?$", re.I)
_CLOSE_OTHER_BARE_RE = re.compile(r"^(?:close|ferme)\s+(?:all\s+)?(?:the\s+)?(?:other\s+tabs|autres\s+onglets)$", re.I)
_KEEP_ONLY_TAB_RE = re.compile(r"^keep\s+only\s+(?:the\s+)?(.+?)(?:\s+tab)?$", re.I)
_YT_HOME_RE = re.compile(r"^(?:(?:(?:go\s+)?back\s+to|open|go\s+to|show|retourne\s+sur|ouvre)\s+)?(?:the\s+|l['\u2019])?(?:youtube\s+home(?:\s+page)?|accueil\s+youtube)$", re.I)
_YT_PLAYLISTS_RE = re.compile(r"^(?:(?:open|go\s+to|show|ouvre)\s+)?(?:my\s+|mes\s+)?(?:playlists?\s+on\s+youtube|youtube\s+playlists?)$", re.I)
_YT_HISTORY_RE = re.compile(r"^(?:(?:open|go\s+to|show|ouvre)\s+)?(?:my\s+|mon\s+)?(?:(?:watch\s+)?history\s+on\s+youtube|youtube\s+(?:watch\s+)?history|historique\s+youtube)$", re.I)
_GLUED_DOMAIN_RE = re.compile(r"^(?:open|ouvre)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.(?:com|org|net|io|ai|dev|app|tv|gg|co|ca|fr))$", re.I)
_EXPLICIT_CLICK_RE = re.compile(r"^(?:click(?:\s+on)?|press|tap(?:\s+on)?|select|hit|clique(?:\s+sur)?|appuie(?:\s+sur)?)\s+(?:the\s+)?(.+?)(?:\s+(?:button|link|tab|icon|item))?$", re.I)
_OPEN_DOM_RE = re.compile(r"^(?:open|ouvre)\s+(?:the\s+)?(.+?)(?:\s+(?:button|link|tab|icon|item))?$", re.I)

_BROWSER_ALIASES: dict[str, tuple[str, ...]] = {"brave browser": ("brave",), "google chrome": ("chrome",), "microsoft edge": ("edge",), "mozilla firefox": ("firefox",)}
_LOCAL_FAMILIES: tuple[str, ...] = ("qwen2.5", "qwen3", "llama3.2", "phi", "gemma", "mistral")
_SMALL_SIZE_RE = re.compile(r"(?:^|[:_-])(0\.5|1|1\.5|1\.7|2|3|4)b\b", re.I)
_EMBED_MODEL_RE = re.compile(r"(?:embed|bge|mxbai|rerank)", re.I)
_CLOUD_PROVIDERS: tuple[tuple[str, str, str], ...] = (
    ("OPENAI_API_KEY", "https://api.openai.com/v1/chat/completions", "gpt-4.1-mini"),
    ("GEMINI_PAID_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "gemini-2.5-flash"),
    ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "gemini-2.5-flash"),
    ("GROQ_API_KEY", "https://api.groq.com/openai/v1/chat/completions", "llama-3.1-8b-instant"),
    ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/chat/completions", "openai/gpt-4.1-mini"),
    ("DEEPSEEK_API_KEY", "https://api.deepseek.com/chat/completions", "deepseek-chat"),
)
_SIMPLE_ACTION_MAP: dict[ActionKind, tuple[CommandAction, ExecutionMethod]] = {
    ActionKind.MEDIA_CONTROL: (CommandAction.MEDIA, ExecutionMethod.OS_ADAPTER),
    ActionKind.VOLUME_CONTROL: (CommandAction.VOLUME, ExecutionMethod.OS_ADAPTER),
    ActionKind.DICTATE_TEXT: (CommandAction.DICTATE, ExecutionMethod.OS_ADAPTER),
    ActionKind.CANCEL: (CommandAction.CANCEL, ExecutionMethod.CONTROL),
}
_WM_SCROLL_CMDS: frozenset[str] = frozenset({"scroll", "slow_scroll", "scroll_top", "scroll_bottom"})
_WM_TAB_FOCUS_CMDS: frozenset[str] = frozenset({"next_tab", "prev_tab", "reopen_tab"})

COMMAND_FORM_SYSTEM_PROMPT = (
    "Fill an OpenDive CommandForm as strict JSON only (no prose, no extra keys).\n"
    'Schema: {"utterance": str, "window": str, "must_be_visible": bool, '
    '"action": one of ' + json.dumps([a.value for a in CommandAction]) + ", "
    '"target": str, "method": one of ' + json.dumps([m.value for m in ExecutionMethod]) + ", "
    '"params": object, "confidence": 0.0-1.0, "missing_info": str|null, '
    '"question_options": list[str], "risk": "green"|"yellow"|"red", "summary": str}.\n'
    "Prefer browser_bridge when browser_bridge_connected is true and a DOM element/tab matches; "
    "use vision/vision_task only when no direct DOM/OS/URL target exists; use ask_user if ambiguous."
)


@dataclass(frozen=True, slots=True)
class _SyntheticApp:
    name: str
    path: str = ""
    bundle_id: str | None = None
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _LocalBackend:
    kind: Literal["ollama", "openai_compat"]
    url: str
    model: str


def _effective_risk(utterance: str, default: RiskTier = RiskTier.GREEN) -> RiskTier:
    return RiskTier.RED if is_destructive_utterance(utterance)[0] else default


def _dom_label(el: Mapping[str, Any]) -> str:
    for key in ("label", "text", "name", "ariaLabel", "aria_label", "title"):
        if isinstance((val := el.get(key)), str) and val.strip():
            return " ".join(val.strip().split())
    return ""


def _click_dom_form(
    utterance: str, query: str, dom_elements: Sequence[Mapping[str, Any]], *, window: str, risk: RiskTier
) -> CommandForm | None:
    q = " ".join(query.strip().split()).lower()
    if not q:
        return None
    best: tuple[float, int, str, Any] | None = None
    word_re = re.compile(rf"\b{re.escape(q)}\b") if len(q) >= 3 else None
    for el in dom_elements:
        if not (label := _dom_label(el)):
            continue
        low = label.lower()
        score = 100.0 if q == low else (92.0 if word_re and word_re.search(low) else (float(fuzz.WRatio(q, low)) if len(q) >= 3 and len(low) >= 2 else 0.0))
        if score >= 85.0 and (best is None or (score, -len(label)) > (best[0], best[1])):
            best = (score, -len(label), label, el.get("ref"))
    if best is None:
        return None
    params: dict[str, Any] = {"query": best[2], **({"ref": best[3]} if best[3] is not None else {})}
    return CommandForm(utterance=utterance, window=window, action=CommandAction.CLICK_DOM, target=best[2], method=ExecutionMethod.BROWSER_BRIDGE, params=params, confidence=round(min(1.0, best[0] / 100.0), 4), risk=risk, summary=f"Click '{best[2]}'")


def _effective_apps(apps: Sequence[Any], probe: ContextProbe, default_browser: str) -> list[Any]:
    out: list[Any] = list(apps)
    seen = {str(getattr(a, "name", "")).strip().lower() for a in out}
    for name in (*probe.installed_apps_sample, default_browser):
        key = name.strip().lower()
        if key and key not in seen:
            seen.add(key)
            aliases = _BROWSER_ALIASES.get(key) or ((key.removesuffix(" browser").strip(),) if key.endswith(" browser") else ())
            out.append(_SyntheticApp(name=name.strip(), aliases=aliases))
    return out


def _plan_to_form(
    plan: ActionPlan, *, utterance: str, probe: ContextProbe,
    bridge: bool, default_browser: str, open_tabs: Sequence[Mapping[str, Any]],
) -> CommandForm | None:
    if not plan.steps:
        return None
    step, params = plan.steps[0], dict(plan.steps[0].params)
    risk, conf = _effective_risk(utterance, plan.risk), (1.0 if plan.confidence is None else float(plan.confidence))
    bm = ExecutionMethod.BROWSER_BRIDGE if bridge else ExecutionMethod.OS_ADAPTER
    action: CommandAction | None = None
    method, window, target = ExecutionMethod.OS_ADAPTER, probe.active_app, step.target

    if step.kind in {ActionKind.OPEN_URL, ActionKind.WEB_SEARCH}:
        action, method, window = CommandAction.OPEN_URL, bm, default_browser
    elif step.kind == ActionKind.OPEN_APP:
        action, window = CommandAction.OPEN_APP, step.target
    elif step.kind == ActionKind.FOCUS_WINDOW:
        if params.get("command") == "focus_tab":
            q = step.target.lower()
            for tab in open_tabs:
                if q and (q in str(tab.get("title", "")).lower() or q in str(tab.get("url", "")).lower()):
                    if tab.get("id") is not None:
                        params["tab_id"] = tab["id"]
                    if tab.get("url"):
                        params["tab_url"] = tab["url"]
                    break
            action, method, window = CommandAction.FOCUS_TAB, bm, default_browser
        else:
            action, window = CommandAction.FOCUS_APP, step.target
    elif step.kind == ActionKind.WINDOW_MANAGE:
        cmd_key = str(params.get("command", ""))
        if cmd_key in _WM_SCROLL_CMDS:
            action, window = CommandAction.SCROLL, probe.active_app or default_browser
        elif cmd_key == "close_tab":
            action, method, window = CommandAction.CLOSE_TAB, bm, probe.active_app or default_browser
        elif cmd_key == "new_tab":
            action, method, window = CommandAction.NEW_TAB, bm, default_browser
        elif cmd_key in _WM_TAB_FOCUS_CMDS:
            action, method, window, target = CommandAction.FOCUS_TAB, bm, default_browser, cmd_key
    elif (mapped := _SIMPLE_ACTION_MAP.get(step.kind)) is not None:
        action, method = mapped

    if action is None:
        return None
    return CommandForm(utterance=utterance, window=window, action=action, target=target, method=method, params=params, confidence=conf, risk=risk, summary=plan.summary)


def fill_command_form_deterministic(
    utterance: str, *, probe: ContextProbe, browser_bridge_connected: bool = False,
    default_browser: str = "Brave Browser", dom_elements: Sequence[Mapping[str, Any]] = (),
    open_tabs: Sequence[Mapping[str, Any]] = (), apps: Sequence[Any] = (), macros: MacrosFile | None = None,
) -> CommandForm | None:
    """Layer-0 deterministic CommandForm slot-filler (< 2 ms, zero network)."""
    raw = " ".join(utterance.strip().split())
    if not raw:
        return None
    if DICTATE_RE.match(raw) is not None and (p := match_tier0(raw, macros=macros, apps=apps, trigger_source=probe.trigger_source)) is not None:
        return _plan_to_form(p, utterance=utterance, probe=probe, bridge=browser_bridge_connected, default_browser=default_browser, open_tabs=open_tabs)

    base = _TRAILING_PUNCT_RE.sub("", strip_conversational_lead_in(raw)).strip()
    trimmed = _TRAILING_LOC_RE.sub("", base).strip() or base
    low, risk = trimmed.lower(), _effective_risk(utterance)
    bm = ExecutionMethod.BROWSER_BRIDGE if browser_bridge_connected else ExecutionMethod.OS_ADAPTER

    if browser_bridge_connected:
        if (mk := _CLOSE_OTHER_KEEP_RE.match(trimmed) or _KEEP_ONLY_TAB_RE.match(trimmed)) is not None:
            keep = mk.group(1).strip()
            return CommandForm(utterance=utterance, window=default_browser, action=CommandAction.CLOSE_OTHER_TABS, target=keep, method=ExecutionMethod.BROWSER_BRIDGE, params={"keep_query": keep}, risk=risk, summary=f"Close all tabs except {keep}")
        if _CLOSE_OTHER_BARE_RE.match(trimmed) is not None:
            return CommandForm(utterance=utterance, window=default_browser, action=CommandAction.CLOSE_OTHER_TABS, target="", method=ExecutionMethod.BROWSER_BRIDGE, params={}, risk=risk, summary="Close other tabs")

    if _YT_HOME_RE.match(trimmed) is not None:
        if browser_bridge_connected and probe.active_url and "youtube.com" in probe.active_url.lower():
            return CommandForm(utterance=utterance, window=probe.active_app or default_browser, action=CommandAction.CLICK_DOM, target="Home", method=ExecutionMethod.BROWSER_BRIDGE, params={"query": "Home", "fallback_url": "https://www.youtube.com"}, risk=risk, summary="Go to YouTube Home")
        return CommandForm(utterance=utterance, window=default_browser, action=CommandAction.OPEN_URL, target="https://www.youtube.com", method=bm, params={"url": "https://www.youtube.com", "site": "youtube"}, risk=risk, summary="Open YouTube Home")
    for pat, url, label in ((_YT_PLAYLISTS_RE, "https://www.youtube.com/feed/playlists", "Open YouTube Playlists"), (_YT_HISTORY_RE, "https://www.youtube.com/feed/history", "Open YouTube History")):
        if pat.match(trimmed) is not None:
            return CommandForm(utterance=utterance, window=default_browser, action=CommandAction.OPEN_URL, target=url, method=bm, params={"url": url, "site": "youtube"}, risk=risk, summary=label)

    if not any(m in low for m in _COMPOUND_MARKERS):
        if (sm := OPEN_SITE_RE.match(trimmed) or OPEN_GLUED_SITE_RE.match(trimmed)) is not None:
            site = sm.group(1).lower()
            return CommandForm(utterance=utterance, window=default_browser, action=CommandAction.OPEN_URL, target=KNOWN_WEB_SITES[site], method=bm, params={"site": site, "url": KNOWN_WEB_SITES[site]}, risk=risk, summary=f"Open {site}")
        if (dm := OPEN_DOMAIN_RE.match(trimmed) or _GLUED_DOMAIN_RE.match(trimmed)) is not None:
            host = dm.group(1).strip()
            return CommandForm(utterance=utterance, window=default_browser, action=CommandAction.OPEN_URL, target=f"https://{host}", method=bm, params={"url": f"https://{host}"}, risk=risk, summary=f"Open {host}")

    if browser_bridge_connected and dom_elements and (cm := _EXPLICIT_CLICK_RE.match(trimmed)) is not None and (dom_form := _click_dom_form(utterance, cm.group(1), dom_elements, window=probe.active_app or default_browser, risk=risk)) is not None:
        return dom_form

    eff_apps = _effective_apps(apps, probe, default_browser)
    plan = match_tier0(trimmed, macros=macros, apps=eff_apps, trigger_source=probe.trigger_source) or match_parametric(trimmed, macros=macros, trigger_source=probe.trigger_source)
    if plan is not None and (form := _plan_to_form(plan, utterance=utterance, probe=probe, bridge=browser_bridge_connected, default_browser=default_browser, open_tabs=open_tabs)) is not None:
        return form
    if browser_bridge_connected and dom_elements and (om := _OPEN_DOM_RE.match(trimmed)) is not None:
        return _click_dom_form(utterance, om.group(1), dom_elements, window=probe.active_app or default_browser, risk=risk)
    return None


def _pick_ollama_model(models: Sequence[Mapping[str, Any]]) -> str | None:
    scored: list[tuple[int, int, str]] = []
    for idx, entry in enumerate(models):
        name = str(entry.get("name") or entry.get("model") or "").strip()
        if not name or _EMBED_MODEL_RE.search(name):
            continue
        low = name.lower()
        fam = next((i for i, f in enumerate(_LOCAL_FAMILIES) if f in low), 99)
        scored.append((fam * 2 + (0 if _SMALL_SIZE_RE.search(low) else 1), int(s) if isinstance((s := entry.get("size")), int) else idx, name))
    return min(scored)[2] if scored else next((n for e in models if (n := str(e.get("name") or e.get("model") or "").strip())), None)


def _extract_json(raw: str) -> dict[str, Any]:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.S).strip() if raw.strip().startswith("```") else raw.strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start or not isinstance((loaded := json.loads(text[start : end + 1])), dict):
        raise ValueError("Expected JSON object")
    return loaded


class CommandFormFiller:
    """Layer-1 async local-first / cloud-fallback text-only CommandForm LLM filler."""

    def __init__(
        self, *, transport: httpx.AsyncBaseTransport | None = None, env: Mapping[str, str] | None = None,
        local_timeout_s: float = 1.5, cloud_timeout_s: float = 2.0, cache_ttl_s: float = 30.0,
    ) -> None:
        self._transport, self._env = transport, (dict(env) if env is not None else os.environ)
        self._local_timeout_s, self._cloud_timeout_s = max(0.1, float(local_timeout_s)), max(0.1, float(cloud_timeout_s))
        self._cache_ttl_s = max(0.0, float(cache_ttl_s))
        self._cached_local: tuple[float, _LocalBackend | None] | None = None

    async def _discover_local(self) -> _LocalBackend | None:
        now = time.monotonic()
        if self._cached_local is not None and (now - self._cached_local[0]) < self._cache_ttl_s:
            return self._cached_local[1]
        found: _LocalBackend | None = None
        host = self._env.get("OLLAMA_HOST", "").strip() or "http://127.0.0.1:11434"
        base = (host if host.startswith(("http://", "https://")) else f"http://{host}").rstrip("/")
        async with httpx.AsyncClient(timeout=min(self._local_timeout_s, 0.8), transport=self._transport) as client:
            try:
                resp = await client.get(f"{base}/api/tags")
                if resp.status_code == 200 and isinstance((models := resp.json().get("models")), list) and (model := _pick_ollama_model(models)):
                    found = _LocalBackend("ollama", f"{base}/api/chat", model)
            except (httpx.HTTPError, ValueError, TypeError):
                pass
            if found is None:
                for url_base in ("http://127.0.0.1:1234", "http://127.0.0.1:8080"):
                    try:
                        resp = await client.get(f"{url_base}/v1/models")
                        data = resp.json().get("data") if resp.status_code == 200 else None
                        if isinstance(data, list) and data and isinstance(data[0], dict) and (mid := str(data[0].get("id", "")).strip()):
                            found = _LocalBackend("openai_compat", f"{url_base}/v1/chat/completions", mid)
                            break
                    except (httpx.HTTPError, ValueError, TypeError):
                        continue
        self._cached_local = (now, found)
        return found

    async def _post_chat(
        self, kind: Literal["ollama", "openai_compat"], url: str, model: str, user_prompt: str,
        *, timeout_s: float, api_key: str | None = None,
    ) -> str | None:
        headers = {"Content-Type": "application/json", "Accept": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})}
        msgs = [{"role": "system", "content": COMMAND_FORM_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
        payload: dict[str, Any] = (
            {"model": model, "stream": False, "format": "json", "think": False, "options": {"temperature": 0, "num_predict": 160}, "messages": msgs}
            if kind == "ollama"
            else {"model": model, "temperature": 0, "max_tokens": 160, "response_format": {"type": "json_object"}, "messages": msgs}
        )
        try:
            async with httpx.AsyncClient(timeout=timeout_s, transport=self._transport) as client:
                resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code >= 400:
                return None
            body = resp.json()
            msg = body.get("message", {}) if kind == "ollama" else (body.get("choices", [{}])[0].get("message", {}) if isinstance(body.get("choices"), list) and body["choices"] else {})
            return msg.get("content") if isinstance(msg, dict) and isinstance(msg.get("content"), str) else None
        except (httpx.HTTPError, ValueError, TypeError, AttributeError, IndexError):
            return None

    def _validate(self, raw: str, utterance: str, filled_by: Literal["tier1_local_llm", "tier1_cloud_llm"]) -> CommandForm | None:
        try:
            payload = _extract_json(raw)
            payload["utterance"], payload["filled_by"] = utterance, filled_by
            form = CommandForm.model_validate(payload)
        except (ValidationError, ValueError, KeyError, TypeError):
            return None
        return form.model_copy(update={"risk": RiskTier.RED}) if is_destructive_utterance(utterance)[0] and form.risk != RiskTier.RED else form

    async def fill(
        self, utterance: str, *, probe: ContextProbe, browser_bridge_connected: bool = False,
        default_browser: str = "Brave Browser", dom_elements: Sequence[Mapping[str, Any]] = (),
        open_tabs: Sequence[Mapping[str, Any]] = (), installed_apps: Sequence[str] = (),
    ) -> CommandForm | None:
        """Fill a CommandForm via local LLM first, falling back to a fast cloud LLM."""
        if not utterance.strip():
            return None
        user_prompt = json.dumps({
            "utterance": utterance, "active_app": probe.active_app, "active_window_title": probe.active_window_title,
            "active_url": probe.active_url, "default_browser": default_browser, "browser_bridge_connected": browser_bridge_connected,
            "open_tabs": [t for t in (str(x.get("title") or x.get("url") or "").strip()[:80] for x in open_tabs[:10]) if t],
            "dom_elements": [d for d in (_dom_label(el)[:60] for el in dom_elements[:25]) if d],
            "installed_apps_sample": [str(a).strip()[:48] for a in (installed_apps or probe.installed_apps_sample)[:20] if str(a).strip()],
        }, ensure_ascii=False)
        if (local := await self._discover_local()) is not None:
            if (content := await self._post_chat(local.kind, local.url, local.model, user_prompt, timeout_s=self._local_timeout_s)) is not None:
                return self._validate(content, utterance, "tier1_local_llm")
            self._cached_local = None
        for key_env, url, model in _CLOUD_PROVIDERS:
            if (api_key := self._env.get(key_env, "").strip()) and (content := await self._post_chat("openai_compat", url, model, user_prompt, timeout_s=self._cloud_timeout_s, api_key=api_key)) is not None:
                return self._validate(content, utterance, "tier1_cloud_llm")
        return None


__all__ = ["COMMAND_FORM_SYSTEM_PROMPT", "CommandFormFiller", "fill_command_form_deterministic"]
