"""Sandboxed local Mini Apps (zero network, zero filesystem, zero Tauri IPC access).

Supports instant (< 5 ms, $0) built-in Bone Plate utility apps:
- Pomodoro Timer ("make me a pomodoro timer")
- Tip Calculator ("make me a tip calculator")
- Unit Converter ("build a unit converter mini app")
- Countdown Timer ("create a countdown timer widget")
- Scratchpad ("make a quick scratchpad mini app")
- JSON Formatter ("make a json formatter mini app")

Every mini app HTML document passes through ``sanitize_mini_app_html`` which strips
external scripts, network primitives, IPC hooks, iframes, and injects a strict
Content-Security-Policy (``default-src 'none'; connect-src 'none'; frame-src 'none'``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import uuid4

from opendive_daemon.dispatch_helpers import DispatchOutcome
from opendive_protocol import events as ev
from opendive_protocol.events import DaemonState, ExecutionTier

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon

MINI_APP_CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
    "img-src data:; connect-src 'none'; frame-src 'none'; object-src 'none'; "
    "base-uri 'none'; form-action 'none';"
)

_FORBIDDEN_RE = re.compile(
    r"(?is)(?:<iframe\b|<object\b|<embed\b|<link\b|<script[^>]+src\s*=|\b__TAURI__\b|\b__TAURI_INTERNALS__\b"
    r"|\bfetch\s*\(|\bXMLHttpRequest\b|\bWebSocket\b|\bEventSource\b|\bwindow\.open\s*\(|\bdocument\.cookie\b"
    r"|\bnavigator\.sendBeacon\b|https?://|wss?://)"
)
_MINI_APP_INTENT_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:make|build|create|open|spin\s+up|launch)\s+(?:me\s+)?(?:a\s+|an\s+)?"
    r"(?:(?:quick|simple|small|little)\s+)?(?P<kind>pomodoro(?:\s+timer)?|tip\s+calculator|unit\s+converter|"
    r"countdown(?:\s+timer)?|scratchpad|notepad\s+widget|json\s+formatter)"
    r"(?:\s+(?:mini[- ]?app|widget|tool|app))?[.!?\s]*$"
)

_BASE_CSS = (
    "*{box-sizing:border-box}body{margin:0;padding:16px;background:#121316;color:#ece9e2;"
    "font:14px/1.45 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}"
    "h1{margin:0 0 12px;font-size:15px;letter-spacing:.04em;color:#f5a623;text-transform:uppercase}"
    "label{display:block;font-size:12px;color:#9da3ae;margin:8px 0 4px}"
    "input,select,textarea{width:100%;padding:8px 10px;border:1px solid #2d3038;border-radius:6px;"
    "background:#1a1c22;color:#ece9e2;font:14px monospace}"
    "button{padding:8px 12px;border:1px solid #3a3e48;border-radius:6px;background:#23262e;"
    "color:#ece9e2;cursor:pointer;font-weight:600}button.primary{background:#f5a623;color:#121316;border-color:#f5a623}"
    ".row{display:flex;gap:8px;margin-top:10px}.big{font:700 44px/1.1 monospace;margin:12px 0;text-align:center}"
    ".card{background:#181a20;border:1px solid #2a2d35;border-radius:8px;padding:12px;margin-top:10px}"
)


@dataclass(frozen=True, slots=True)
class MiniAppSpec:
    """Validated sandboxed mini app payload ready to emit to the Tauri shell."""

    app_id: str
    title: str
    html: str
    width: int = 380
    height: int = 440


def _wrap_doc(title: str, body: str, script: str = "") -> str:
    safe_title = re.sub(r"[<>]", "", title).strip()[:64] or "OpenDive Mini App"
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<meta http-equiv='Content-Security-Policy' content=\"{MINI_APP_CSP}\">"
        f"<title>{safe_title}</title><style>{_BASE_CSS}</style></head>"
        f"<body><h1>{safe_title}</h1>{body}<script>{script}</script></body></html>"
    )


def sanitize_mini_app_html(raw_html: str) -> str:
    """Enforce zero-network, zero-IPC CSP and reject forbidden tags or network primitives."""
    html = (raw_html or "").strip()
    if not html:
        raise ValueError("Mini app HTML cannot be empty")
    if (m := _FORBIDDEN_RE.search(html)) is not None:
        raise ValueError(f"Blocked unsafe mini app construct: {m.group(0)!r}")
    if "Content-Security-Policy" not in html:
        csp_meta = f"<meta http-equiv='Content-Security-Policy' content=\"{MINI_APP_CSP}\">"
        if "<head>" in html.lower():
            html = re.sub(r"(?i)<head>", f"<head>{csp_meta}", html, count=1)
        else:
            html = f"<!doctype html><html><head>{csp_meta}</head><body>{html}</body></html>"
    return html


def _build_pomodoro() -> MiniAppSpec:
    body = (
        "<div class='card'><div id='mode' style='text-align:center;color:#9da3ae'>FOCUS</div>"
        "<div id='clock' class='big'>25:00</div>"
        "<div class='row'><button id='go' class='primary' style='flex:1'>Start</button>"
        "<button id='brk'>5m Break</button><button id='rst'>Reset</button></div></div>"
    )
    script = (
        "let left=1500,t=null;const c=document.getElementById('clock'),m=document.getElementById('mode'),g=document.getElementById('go');"
        "const fmt=s=>`${String(Math.floor(s/60)).padStart(2,'0')}:${String(s%60).padStart(2,'0')}`;"
        "const draw=()=>{c.textContent=fmt(left);};"
        "g.onclick=()=>{if(t){clearInterval(t);t=null;g.textContent='Start';return;}g.textContent='Pause';"
        "t=setInterval(()=>{if(left>0){left--;draw();}else{clearInterval(t);t=null;g.textContent='Start';m.textContent='DONE';}},1000);};"
        "document.getElementById('brk').onclick=()=>{clearInterval(t);t=null;g.textContent='Start';left=300;m.textContent='BREAK';draw();};"
        "document.getElementById('rst').onclick=()=>{clearInterval(t);t=null;g.textContent='Start';left=1500;m.textContent='FOCUS';draw();};"
    )
    return MiniAppSpec(app_id="mini-pomodoro", title="Pomodoro Timer", html=_wrap_doc("Pomodoro Timer", body, script), width=340, height=260)


def _build_tip_calculator() -> MiniAppSpec:
    body = (
        "<label>Bill Amount ($)</label><input id='bill' type='number' step='0.01' value='50'>"
        "<label>Tip (%)</label><input id='tip' type='number' step='1' value='18'>"
        "<label>Split Between</label><input id='split' type='number' min='1' value='1'>"
        "<div class='card'><div id='out' class='big' style='font-size:28px'>$59.00</div>"
        "<div id='sub' style='text-align:center;color:#9da3ae'>Tip $9.00 · Per person $59.00</div></div>"
    )
    script = (
        "const ids=['bill','tip','split'].map(i=>document.getElementById(i));"
        "const calc=()=>{const b=Math.max(0,+ids[0].value||0),p=Math.max(0,+ids[1].value||0),s=Math.max(1,Math.floor(+ids[2].value||1));"
        "const tip=b*p/100,tot=b+tip,each=tot/s;document.getElementById('out').textContent='$'+tot.toFixed(2);"
        "document.getElementById('sub').textContent=`Tip $${tip.toFixed(2)} · Per person $${each.toFixed(2)}`;};"
        "ids.forEach(el=>el.addEventListener('input',calc));calc();"
    )
    return MiniAppSpec(app_id="mini-tip", title="Tip Calculator", html=_wrap_doc("Tip Calculator", body, script), width=360, height=390)


def _build_unit_converter() -> MiniAppSpec:
    body = (
        "<label>Conversion</label><select id='kind'>"
        "<option value='c2f'>Celsius -> Fahrenheit</option><option value='f2c'>Fahrenheit -> Celsius</option>"
        "<option value='km2mi'>Kilometers -> Miles</option><option value='mi2km'>Miles -> Kilometers</option>"
        "<option value='kg2lb'>Kilograms -> Pounds</option><option value='lb2kg'>Pounds -> Kilograms</option>"
        "<option value='cm2in'>Centimeters -> Inches</option><option value='in2cm'>Inches -> Centimeters</option></select>"
        "<label>Value</label><input id='val' type='number' step='any' value='100'>"
        "<div class='card'><div id='out' class='big' style='font-size:28px'>212.00 °F</div></div>"
    )
    script = (
        "const k=document.getElementById('kind'),v=document.getElementById('val'),o=document.getElementById('out');"
        "const fns={c2f:x=>[x*9/5+32,'°F'],f2c:x=>[(x-32)*5/9,'°C'],km2mi:x=>[x*0.621371,'mi'],mi2km:x=>[x/0.621371,'km'],"
        "kg2lb:x=>[x*2.20462,'lb'],lb2kg:x=>[x/2.20462,'kg'],cm2in:x=>[x/2.54,'in'],in2cm:x=>[x*2.54,'cm']};"
        "const upd=()=>{const x=+v.value||0,[r,u]=fns[k.value](x);o.textContent=`${r.toFixed(2)} ${u}`;};"
        "k.onchange=upd;v.oninput=upd;upd();"
    )
    return MiniAppSpec(app_id="mini-units", title="Unit Converter", html=_wrap_doc("Unit Converter", body, script), width=360, height=320)


def _build_countdown() -> MiniAppSpec:
    body = (
        "<label>Minutes</label><input id='mins' type='number' min='0' value='5'>"
        "<div class='card'><div id='clock' class='big'>05:00</div>"
        "<div class='row'><button id='go' class='primary' style='flex:1'>Start</button><button id='rst'>Reset</button></div></div>"
    )
    script = (
        "let left=300,t=null;const c=document.getElementById('clock'),m=document.getElementById('mins'),g=document.getElementById('go');"
        "const draw=()=>{c.textContent=`${String(Math.floor(left/60)).padStart(2,'0')}:${String(left%60).padStart(2,'0')}`;};"
        "m.oninput=()=>{if(!t){left=Math.max(0,Math.round((+m.value||0)*60));draw();}};"
        "g.onclick=()=>{if(t){clearInterval(t);t=null;g.textContent='Start';return;}g.textContent='Pause';"
        "t=setInterval(()=>{if(left>0){left--;draw();}else{clearInterval(t);t=null;g.textContent='Start';}},1000);};"
        "document.getElementById('rst').onclick=()=>{clearInterval(t);t=null;g.textContent='Start';left=Math.max(0,Math.round((+m.value||0)*60));draw();};"
    )
    return MiniAppSpec(app_id="mini-countdown", title="Countdown Timer", html=_wrap_doc("Countdown Timer", body, script), width=340, height=310)


def _build_scratchpad() -> MiniAppSpec:
    body = (
        "<textarea id='pad' rows='12' placeholder='Local sandboxed notes (zero network, zero disk)...'></textarea>"
        "<div id='meta' style='margin-top:8px;font-size:12px;color:#9da3ae'>0 words · 0 chars</div>"
    )
    script = (
        "const p=document.getElementById('pad'),m=document.getElementById('meta');"
        "p.oninput=()=>{const s=p.value.trim();const w=s?s.split(/\\s+/).length:0;m.textContent=`${w} words · ${p.value.length} chars`;};"
    )
    return MiniAppSpec(app_id="mini-scratchpad", title="Scratchpad", html=_wrap_doc("Scratchpad", body, script), width=420, height=380)


def _build_json_formatter() -> MiniAppSpec:
    body = (
        "<textarea id='src' rows='10' placeholder='Paste JSON here...'></textarea>"
        "<div class='row'><button id='fmt' class='primary' style='flex:1'>Format</button><button id='min'>Minify</button></div>"
        "<div id='st' style='margin-top:8px;font-size:12px;color:#9da3ae'>Ready (100% local)</div>"
    )
    script = (
        "const s=document.getElementById('src'),st=document.getElementById('st');"
        "const run=sp=>{try{s.value=JSON.stringify(JSON.parse(s.value),null,sp);st.textContent='Valid JSON';}"
        "catch(e){st.textContent='Error: '+e.message;}};"
        "document.getElementById('fmt').onclick=()=>run(2);document.getElementById('min').onclick=()=>run(0);"
    )
    return MiniAppSpec(app_id="mini-json", title="JSON Formatter", html=_wrap_doc("JSON Formatter", body, script), width=440, height=400)


def build_builtin_mini_app(utterance: str) -> MiniAppSpec | None:
    """Match a mini-app creation phrase and return a verified, CSP-sandboxed ``MiniAppSpec``."""
    m = _MINI_APP_INTENT_RE.match(" ".join((utterance or "").strip().split()))
    if m is None:
        return None
    kind = m.group("kind").strip().lower()
    if kind.startswith("pomodoro"):
        spec = _build_pomodoro()
    elif kind.startswith("tip"):
        spec = _build_tip_calculator()
    elif kind.startswith("unit"):
        spec = _build_unit_converter()
    elif kind.startswith("countdown"):
        spec = _build_countdown()
    elif kind.startswith("json"):
        spec = _build_json_formatter()
    else:
        spec = _build_scratchpad()
    sanitize_mini_app_html(spec.html)
    return spec


def try_handle_mini_app_command(
    daemon: HeadlessDaemon, text: str, *, stt_ms: float = 0.0
) -> DispatchOutcome | None:
    """Launch a sandboxed local Mini App in < 5 ms with zero network/IPC permissions."""
    spec = build_builtin_mini_app(text)
    if spec is None:
        return None
    if daemon.fsm.state == DaemonState.ARMED:
        daemon._emit(daemon.fsm.complete("mini_app_opened"))
    daemon._emit(
        ev.MiniAppEvent(
            app_id=spec.app_id,
            title=spec.title,
            html=spec.html,
            width=spec.width,
            height=spec.height,
        )
    )
    msg = f"Opened sandboxed mini app: {spec.title}"
    daemon._emit(
        ev.ActionResultEvent(
            action_id=f"mini-{uuid4().hex[:8]}",
            status="ok",
            message=msg,
            tier=ExecutionTier.TIER0,
            latency_ms=max(0.0, stt_ms),
            model_calls=0,
        )
    )
    return DispatchOutcome(
        status="executed",
        state=daemon.fsm.state,
        tier="mini_app",
        message=msg,
        total_ms=max(0.0, stt_ms),
    )


__all__ = [
    "MINI_APP_CSP",
    "MiniAppSpec",
    "build_builtin_mini_app",
    "sanitize_mini_app_html",
    "try_handle_mini_app_command",
]
