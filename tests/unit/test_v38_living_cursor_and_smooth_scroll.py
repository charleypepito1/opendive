"""Exercise the real overlay scripts with a deterministic display clock and fake native input."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from opendive_os import native_actions as native
from opendive_os.base import AdapterResult

UI = Path(__file__).resolve().parents[2] / "apps/overlay-tauri/ui"


def test_cursor_load_order_and_plate_colors() -> None:
    html = (UI / "overlay.html").read_text(encoding="utf-8")
    assert html.index("js/overlay_agent_cursor.js") < html.index("js/overlay_canvas.js")
    css = (UI / "styles/overlay-canvas.css").read_text(encoding="utf-8").lower()
    assert ".od-agent-cursor" in css and ".od-cursor-trail" in css
    assert "prefers-reduced-motion: reduce" in css
    assert not re.search(r"\b(?:\w*blue|cyan|aqua|teal|navy|indigo|purple|violet)\b", css)
    palette = {"0c0c0c", "1a1a1a", "e8e6e3", "e0a33b", "34d399", "ef4444"}
    assert set(re.findall(r"#([a-f0-9]{3,8})\b", css)) <= palette
    for rgb in re.findall(r"rgba?\(\s*(\d+)[,\s]+(\d+)[,\s]+(\d+)", css):
        assert "".join(f"{int(channel):02x}" for channel in rgb) in palette


_HARNESS = r"""
const assert = require("node:assert/strict"), vm = require("node:vm"), fs = require("node:fs");
const el = name => ({
  name, children: [], dataset: {}, style: {setProperty(k,v) {this[k]=v;}},
  setAttribute(k,v) {this[k]=String(v);},
  append(...kids) {for (const kid of kids) {kid.parent=this; this.children.push(kid);}},
  remove() {this.parent.children.splice(this.parent.children.indexOf(this),1);},
});
const root=el("div"), svg=el("svg"), frames=new Map(), tasks=new Map(), visible=[];
Object.assign(root, {clientWidth:1280, clientHeight:800, querySelector:()=>svg});
let now=0, seq=0, media={matches:false};
const timers={
  setTimeout(fn,ms) {tasks.set(++seq,{fn,at:now+ms}); return seq;},
  clearTimeout(id) {tasks.delete(id);},
};
function advance(ms) {
  const end=now+ms;
  while (tasks.size) {
    const [id,t]=[...tasks].sort((a,b)=>a[1].at-b[1].at)[0];
    if (t.at>end) break;
    tasks.delete(id); now=t.at; t.fn();
  }
  now=end;
  const pending=[...frames.values()]; frames.clear();
  for (const fn of pending) fn(now);
  assert.ok(frames.size<=1);
}
const ctx=vm.createContext({
  window:{matchMedia:()=>media, __TAURI__:{core:{invoke(cmd,args){
    assert.equal(cmd,"set_overlay_visible"); visible.push(args.visible);
  }}}},
  document:{createElement:el,createElementNS:(_,name)=>el(name)},
  ResizeObserver:class {observe() {} unobserve() {}},
  navigator:{platform:"Win32"}, performance:{now:()=>now},
  requestAnimationFrame(fn) {frames.set(++seq,fn); return seq;},
  cancelAnimationFrame(id) {frames.delete(id);},
});
for (const name of ["overlay_animations","overlay_agent_cursor","overlay_canvas"])
  vm.runInContext(fs.readFileSync("js/"+name+".js","utf8"),ctx);
const overlay=ctx.createOverlay(root,timers), send=overlay.dispatchEvent;
const phase=phase=>send({type:"status_update",phase});
const highlight=(style,opts={})=>send({type:"overlay_highlight",style,target_id:"a",
  bounds:{x:120,y:220,width:80,height:40},...opts});
const nodes=n=>[n,...n.children.flatMap(nodes)];
const find=cls=>nodes(root).filter(n=>n.className===cls);
const cursor=()=>find("od-agent-cursor")[0];
function xy() {
  const m=cursor().style.transform.match(/translate3d\(([-.\d]+)px,\s*([-.\d]+)px,/);
  return [+m[1],+m[2]];
}
function near(x,y) {
  const [a,b]=xy();
  assert.ok(Math.hypot(a-x,b-y)<.01, [a,b,x,y]);
}
function idle() {
  assert.equal(overlay.getActiveCount(),0);
  assert.equal(frames.size+tasks.size+root.children.length+svg.children.length,0);
  assert.deepEqual(visible.splice(0),[true,false]);
}
"""


@pytest.mark.parametrize("script", [
    r"""
for (const p of ["thinking","seeing"]) {
  phase(p); near(640,400); assert.deepEqual(visible,[true]);
  assert.equal(find("od-cursor-trail").length,10);
  for (let i=1;i<=8;i++) {
    advance(200);
    near(640+26*Math.sin(i*Math.PI/4),400+13*Math.sin(i*Math.PI/2));
  }
  send({type:"state_changed",state:"IDLE"});
  assert.equal(frames.size,0); advance(179); assert.deepEqual(visible,[true]);
  advance(1); idle();
}
""",
    r"""
phase("seeing"); advance(100);
const [x,y]=xy();
highlight("seeing"); near(x,y); advance(110);
const [a,b]=xy(), dx=160-x, dy=240-y;
assert.ok(Math.abs((a-x)*dy-(b-y)*dx)>100); // Off the chord.
assert.ok(Math.abs(((a-x)*dx+(b-y)*dy)/(dx*dx+dy*dy)-.875)<.001);
advance(110); near(160,240);
advance(400); near(186,240); // Region TTL expired while the model is still thinking.
highlight("click",{bounds:{x:840,y:60,width:40,height:60}});
phase("acting"); advance(220); near(860,90);
assert.ok(cursor().style.transform.includes("scale(0.88)"));
advance(140); near(860,90);
send({type:"state_changed",state:"HELD"}); advance(180); idle();
""",
    r"""
phase("thinking"); highlight("scroll_down",{bounds:{x:0,y:0,width:1280,height:800}});
advance(220); near(1234,400);
highlight("slow_scroll",{label:"Slow-scroll up"}); advance(220); near(160,240);
send({type:"action_result"}); assert.equal(frames.size,0); advance(100);
phase("thinking"); advance(100); assert.deepEqual(visible,[true]);
send({type:"blindfold_status",active:true}); idle();
phase("seeing"); highlight("type"); assert.equal(visible.length+frames.size,0);
send({type:"blindfold_status",active:false});
highlight("seeing"); advance(100); assert.equal(frames.size,1);
send({type:"overlay_clear",target_id:"a"}); assert.equal(frames.size,0);
advance(180); idle();
""",
    r"""
for (const style of ["double_click","right_click","direct_hit","type","scroll_up"]) {
  phase("thinking"); advance(130);
  highlight("focus",{target_id:"old",ttl_ms:160}); advance(100);
  const [x,y]=xy();
  highlight(style,{ttl_ms:420,bounds:{x:350,y:100,width:60,height:100}}); near(x,y);
  advance(220); near(380,150);
  assert.deepEqual(visible,[true]);
  if (style==="scroll_up") assert.match(cursor().style.transform,/rotate\(-/);
  else if (style!=="type") {
    assert.equal(svg.children[0].style["--od-landing"],"220ms");
    assert.match(cursor().style.transform,/scale\(0.88\)/);
  }
  advance(380); idle(); // Lost clear falls back to the cue's TTL and a single fade.
}
phase("thinking"); send({type:"action_result"}); advance(30);
send({type:"blindfold_status",active:true}); idle();
""",
    r"""
media.matches=true;
phase("thinking"); advance(400); near(640,400);
highlight("focus"); near(160,240); assert.equal(frames.size,0);
overlay.clear(); idle();
media.matches=false;
delete ctx.requestAnimationFrame; delete ctx.navigator; delete ctx.performance;
const fallback=ctx.createOverlay(root,timers);
fallback.dispatchEvent({type:"status_update",phase:"thinking"}); near(640,400);
fallback.clear(); idle();
""",
])
def test_living_cursor_in_node(script: str) -> None:
    subprocess.run(["node", "-e", _HARNESS + script], cwd=UI, check=True)


def test_smooth_scroll_signed_totals_and_easing() -> None:
    for total in range(-3600, 3601):
        steps = native._smooth_scroll_steps(total)
        assert sum(steps) == total
        assert all(step * total > 0 for step in steps)
        if abs(total) >= 120:
            assert 5 <= len(steps) <= 6
            sizes = list(map(abs, steps))
            assert sizes[0] < sizes[1] < sizes[2]
            assert sizes[-1] < sizes[-2] < sizes[-3]


def test_native_scroll_preserves_distance_tag_and_focus(monkeypatch: pytest.MonkeyPatch) -> None:
    mouse, pause, focus, position = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(native.sys, "platform", "win32")
    monkeypatch.setattr(native, "restore_non_hud_focus", focus)
    monkeypatch.setattr(native, "_win_set_cursor_tagged", position)
    monkeypatch.setattr(native.time, "sleep", pause)
    win = SimpleNamespace(user32=SimpleNamespace(mouse_event=mouse))
    monkeypatch.setattr(native.ctypes, "windll", win, raising=False)
    for flag in ("OPENDIVE_TEST_MODE", "OPENDIVE_DRY_RUN"):
        monkeypatch.delenv(flag, raising=False)
    assert native.scroll_with_focus_restore("down", 360, x=10, y=20).ok
    focus.assert_called_once()
    position.assert_called_once_with(10, 20, settle_s=0.02)
    assert [c.args[3] for c in mouse.call_args_list] == native._smooth_scroll_steps(-360)
    assert all(c.args[0] == 0x0800 and c.args[4].value == 0x4F444956 for c in mouse.call_args_list)
    assert pause.call_args_list == [call(0.014)] * (mouse.call_count - 1)
    mouse.reset_mock()
    pause.reset_mock()
    assert native.scroll_with_focus_restore("up", 960, x=10, y=20).ok
    packets = [c.args[3] for c in mouse.call_args_list]
    assert all(0 < delta <= 120 for delta in packets)
    assert sum(packets) == 960 and pause.call_args_list == [call(0.014)] * 5
    backend = Mock(return_value=AdapterResult(ok=True, code="ok", message="ok"))
    monkeypatch.setattr(native, "scroll_viewport", backend)
    monkeypatch.setenv("OPENDIVE_TEST_MODE", "1")
    assert native.scroll_with_focus_restore("up", 960, x=10, y=20).ok
    backend.assert_called_once_with("up", 960)
    monkeypatch.setenv("OPENDIVE_DRY_RUN", "1")
    assert native.scroll_with_focus_restore("down").code == "dry_run"
    assert native.slow_scroll().code == "dry_run"
    assert focus.call_count == position.call_count == 3


def test_quartz_easing_and_mid_beat_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    for flag in ("OPENDIVE_TEST_MODE", "OPENDIVE_DRY_RUN"):
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setattr(native.sys, "platform", "darwin")
    monkeypatch.setattr(native, "_macos_ax_trusted", lambda: True)
    monkeypatch.setattr(native, "_resolve_safe_scroll_point", lambda x, y: None)
    create, post, release = Mock(return_value=3), Mock(), Mock()
    cg = SimpleNamespace(CGEventCreateScrollWheelEvent2=create)
    monkeypatch.setattr(native, "_macos_event_ctx", lambda *_: (cg, post, release, 1))
    monkeypatch.setattr(native._mi, "stamp_macos_event", Mock())
    monkeypatch.setattr(native.time, "sleep", Mock())
    assert native.scroll_with_focus_restore("up", 361).ok
    assert [c.args[3] for c in create.call_args_list] == native._smooth_scroll_steps(361)
    assert post.call_count == 6 and release.call_count == 7
    create.reset_mock()
    result = native.slow_scroll(abort_check=lambda: create.call_count >= 2)
    assert result.code == "aborted"
    assert [c.args[3] for c in create.call_args_list] == native._smooth_scroll_steps(-120)[:2]
    release.assert_called_with(1)
