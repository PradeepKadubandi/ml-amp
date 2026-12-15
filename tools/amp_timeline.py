#!/usr/bin/env python3
"""Render an AMP episode trace as one chronological HTML page.

Usage:  python tools/amp_timeline.py <episode_dir> [-o out.html] [--embed]

<episode_dir> is .../agentic/episodes/<task>__<episode_id>/ (the folder holding trace/).
Per model turn it shows: thinking (summarized), text, the code sent to the python tool,
what the harness did while that code ran (SDK execute/plan/segment/... calls, sim motion
chunks, perception passes), the tool's stdout/stderr, the images the model looked at,
and the harness storyboard frames captured in that window. The output is written next to
the trace and references images by relative path; --embed inlines them (portable file).
"""
from __future__ import annotations

import argparse
import base64
import bisect
import html
import json
import mimetypes
from pathlib import Path


def load(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.open(encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def esc(s) -> str:
    return html.escape("" if s is None else str(s))


def short(v, n=160) -> str:
    s = v if isinstance(v, str) else json.dumps(v, default=str)
    return s if len(s) <= n else s[: n - 1] + "…"


def fmt_t(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 60:d}:{sec % 60:02d}"


class Img:
    def __init__(self, root: Path, embed: bool):
        self.root, self.embed = root, embed

    def src(self, rel: str) -> str:
        if not self.embed:
            return esc(rel)
        p = self.root / rel
        if not p.exists():
            return ""
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


HARNESS_SKIP = {"request", "look"}  # summarised as counts instead of listed


def harness_row(e: dict) -> str:
    kind = e["kind"].rsplit(".", 1)[-1]
    d = e["data"]
    call = d.get("call", "")
    ok = d.get("ok")
    cls = "ok" if ok is True else "bad" if ok is False else "neutral"
    args = short(d.get("args", {}), 220)
    extra = []
    if d.get("message"):
        extra.append(esc(d["message"]))
    for err in d.get("errors", []) or []:
        extra.append(esc(err))
    if "reachable" in d:
        extra.append(f"reachable={d['reachable']}")
    if d.get("object"):
        extra.append(esc(short(d["object"], 120)))
    if kind == "plan" and d.get("n_steps"):
        extra.append(f"{d['n_steps']} steps, {d.get('duration')} s")
    if "dur_s" in d:
        extra.append(f"{d['dur_s']:.2f}s")
    return (f'<div class="hrow {cls}"><span class="tag">{esc(kind)}</span>'
            f'<b>{esc(call)}</b> <code>{esc(args)}</code>'
            + (f'<div class="hmsg">{" · ".join(extra)}</div>' if extra else "") + "</div>")


def server_row(e: dict) -> str:
    d = e["data"]
    if e["kind"] == "server.execute":
        st = d.get("status")
        cls = "ok" if st == "done" else "bad"
        plan = short(d.get("plan", {}), 200)
        bits = [f"steps {d.get('start_step')}→{(d.get('start_step') or 0) + (d.get('n_steps') or 0)}"]
        if d.get("reason"):
            bits.append(esc(d["reason"]))
        if d.get("final_tcp_err_mm") is not None:
            bits.append(f"tcp err {d['final_tcp_err_mm']:.1f} mm")
        if d.get("ee_grip_end"):
            bits.append("grip " + esc(short(d["ee_grip_end"], 80)))
        if d.get("facts"):
            bits.append("facts: " + esc(", ".join(d["facts"][:6])))
        return (f'<div class="hrow sim {cls}"><span class="tag sim">sim chunk {d.get("chunk_id")}</span>'
                f'<b>{esc(d.get("kind"))} · {esc(st)}</b> <code>{esc(plan)}</code>'
                f'<div class="hmsg">{" · ".join(bits)}</div></div>')
    if e["kind"] == "server.perception.pass":
        bits = [f"{len(d.get('objects', []))} objects"]
        for k in ("new", "lost", "moved"):
            if d.get(k):
                bits.append(f"{k}: {esc(', '.join(x if isinstance(x, str) else str(x[0]) for x in d[k][:8]))}")
        return f'<div class="hrow sim neutral"><span class="tag sim">perception</span>{" · ".join(bits)}</div>'
    return ""


def build(ep: Path, embed: bool) -> str:
    tr = ep / "trace"
    agent = load(tr / "agent.jsonl")
    kern = load(tr / "kernel.untrusted.jsonl")
    server = load(tr / "server.jsonl")
    evals = load(tr / "eval.jsonl")
    img = Img(ep, embed)
    rr = json.loads((ep / "robot_result.json").read_text()) if (ep / "robot_result.json").exists() else {}

    run_begin = next((e for e in agent if e["kind"] == "agent.run.begin"), None)
    run_end = next((e for e in agent if e["kind"] == "agent.run.end"), None)
    report = next((e["data"]["report"] for e in agent if e["kind"] == "agent.report"), {})
    over = next((e["data"] for e in agent if e["kind"] == "agent.episode.over"), {})
    ev_end = next((e["data"] for e in evals if e["kind"] == "eval.episode.end"), {})
    t0 = run_begin["t"] if run_begin else agent[0]["t"]

    # turns
    turns: dict[int, dict] = {}
    for e in agent:
        d = e["data"]
        if "turn" not in d:
            continue
        T = turns.setdefault(d["turn"], {"n": d["turn"], "calls": [], "results": {}})
        k = e["kind"]
        if k == "agent.turn.begin":
            T["t"] = e["t"]
        elif k == "agent.llm.response":
            T["content"] = d.get("content", [])
            T["stop"] = d.get("stop_reason")
        elif k == "agent.llm.usage":
            T["usage"] = d
        elif k == "agent.tool.call":
            T["calls"].append(d)
        elif k == "agent.tool.result":
            T["results"][d["id"]] = d
        elif k == "agent.turn.end":
            T["t_end"] = e["t"]
    order = sorted(turns.values(), key=lambda T: T.get("t", 0))
    starts = [T.get("t", 0) for T in order]

    def bucket(t):  # index of turn whose window contains t; -1 = before first turn
        return bisect.bisect_right(starts, t) - 1

    side: dict[int, dict[str, list]] = {}
    for e in agent:
        if e["kind"] == "agent.storyboard":
            side.setdefault(bucket(e["t"]), {}).setdefault("story", []).append(e)
    counts: dict[int, dict[str, int]] = {}
    for e in kern:
        kind = e["kind"].rsplit(".", 1)[-1]
        b = bucket(e["t"])
        if kind in HARNESS_SKIP or (kind == "query" and e["data"].get("depth", 0) > 0):
            counts.setdefault(b, {}).setdefault(kind, 0)
            counts[b][kind] += 1
            continue
        if kind == "connect":
            continue
        side.setdefault(b, {}).setdefault("ev", []).append(e)
    for e in server:
        if (e["kind"] == "server.execute" and e["data"].get("status") != "started") or e["kind"] == "server.perception.pass":
            side.setdefault(bucket(e["t"]), {}).setdefault("ev", []).append(e)

    # running totals
    cost = 0.0
    filmstrip = []
    body = []

    def story_html(evs, anchor):
        out = []
        for s in evs:
            frames = "".join(
                f'<figure><img loading="lazy" src="{img.src("trace/" + b["ref"])}"><figcaption>{esc(b["role"].split(":")[-1])}</figcaption></figure>'
                for b in s["blobs"])
            out.append(f'<div class="story" id="sb{s["seq"]}"><div class="slabel">storyboard · sim step {s["data"].get("step")}'
                       f' · t+{fmt_t(s["t"] - t0)}</div><div class="frames">{frames}</div></div>')
            filmstrip.append((s, anchor))
        return "".join(out)

    def side_html(b, anchor):
        S = side.get(b, {})
        evs = sorted(S.get("ev", []), key=lambda e: e["t"])
        rows = "".join(harness_row(e) if e["src"] == "kernel" else server_row(e) for e in evs)
        c = counts.get(b, {})
        cstr = " · ".join(f"{v} {k}" for k, v in sorted(c.items()))
        h = ""
        if rows or cstr:
            h += (f'<details class="harness" open><summary>harness / sim ({len(evs)} events'
                  + (f"; {esc(cstr)}" if cstr else "") + f')</summary>{rows}</details>')
        h += story_html(S.get("story", []), anchor)
        return h

    setup = side_html(-1, "setup")
    if setup:
        body.append(f'<section class="turn" id="setup"><h2>Before first turn</h2>{setup}</section>')

    for i, T in enumerate(order):
        u = T.get("usage", {})
        cost += u.get("cost_usd", 0) or 0
        step = None
        for r in T["results"].values():
            step = (r.get("obs") or {}).get("step", step)
        anchor = f"t{T['n']}"
        meta = (f't+{fmt_t(T.get("t", t0) - t0)} · sim step {step if step is not None else "?"} · '
                f'model {u.get("latency_s", 0):.1f}s · out {u.get("output_tokens", 0)} tok · cum ${cost:.2f}')
        parts = [f'<section class="turn" id="{anchor}"><h2>Turn {T["n"]}<span class="meta">{esc(meta)}</span></h2>']
        for blk in T.get("content", []):
            if blk["type"] == "thinking" and blk.get("thinking", "").strip():
                parts.append(f'<details class="think" open><summary>thinking (summary)</summary><div>{esc(blk["thinking"])}</div></details>')
            elif blk["type"] == "text" and blk.get("text", "").strip():
                parts.append(f'<div class="text">{esc(blk["text"])}</div>')
        for call in T["calls"]:
            code = (call.get("input") or {}).get("code")
            parts.append(f'<div class="code"><div class="clabel">{esc(call["name"])}</div><pre class="py">'
                         f'{esc(code if code is not None else json.dumps(call.get("input"), indent=1))}</pre></div>')
            r = T["results"].get(call["id"])
            if r:
                status = "error" if (r.get("is_error") or r.get("error") or r.get("timed_out")) else "ok"
                out = r.get("stdout") or ""
                if r.get("stderr"):
                    out += "\n[stderr]\n" + r["stderr"]
                if r.get("error"):
                    out += "\n[error]\n" + short(r["error"], 4000)
                n = out.count("\n")
                parts.append(f'<details class="result {status}" {"open" if n < 40 else ""}><summary>result · {status} · '
                             f'{r.get("duration_s", 0):.1f}s · {n} lines · obs {esc(short(r.get("obs"), 120))}</summary>'
                             f'<pre>{esc(out)}</pre></details>')
                shown = r.get("shown") or []
                if shown:
                    figs = "".join(f'<figure><img loading="lazy" src="{img.src(s["path"])}"><figcaption>{esc(s["path"].split("/")[-1])}</figcaption></figure>' for s in shown)
                    parts.append(f'<div class="shown"><div class="slabel">images returned to the model</div><div class="frames">{figs}</div></div>')
        parts.append(side_html(i, anchor))
        parts.append("</section>")
        body.append("".join(parts))

    # header
    instr = rr.get("instruction", "")
    tot = (run_end or {}).get("data", {}).get("totals", {})
    rep = "".join(f"<h4>{esc(k)}</h4><div class='text'>{esc(v)}</div>" for k, v in report.items())
    succ = rr.get("success")
    header = f"""
<header>
 <h1>{esc(rr.get('task_name', ep.name))} <span class="{ 'ok' if succ else 'bad'}">{'SUCCESS' if succ else 'FAIL'} · score {esc(rr.get('score'))} · {esc(rr.get('reason'))}</span></h1>
 <p class="instr">{esc(instr)}</p>
 <p class="meta">{esc(ev_end.get('arm_id', ''))} · turns {tot.get('turns')} · cost ${tot.get('cost_usd', 0):.2f} ·
 wall {fmt_t(tot.get('wall_s', 0))} (model {fmt_t(tot.get('model_s', 0))}, tools {fmt_t(tot.get('tool_s', 0))}) ·
 sim steps {over.get('last_step')}/{over.get('max_steps')} · ended by {esc(over.get('how'))}</p>
 <details><summary>agent's final report</summary>{rep}</details>
</header>"""

    film = "".join(
        f'<a href="#{a}" data-sb="sb{s["seq"]}" title="step {s["data"].get("step")}"><img loading="lazy" src="{img.src("trace/" + s["blobs"][0]["ref"])}"><span>{s["data"].get("step")}</span></a>'
        for s, a in filmstrip if s["blobs"])
    slides = json.dumps([[img.src("trace/" + b["ref"]) for b in s["blobs"]] + [s["data"].get("step"), a] for s, a in filmstrip])

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{esc(rr.get('task_name', 'episode'))} timeline</title>
<style>{CSS}</style></head><body>
<nav id="film"><div class="nlabel">storyboard (head cam) — click to jump · <button id="play">▶ play</button></div>{film}</nav>
<main>{header}{''.join(body)}</main>
<div id="player" hidden><div id="pframes"></div><div id="pcap"></div><button id="pclose">close</button></div>
<script>const SLIDES={slides};{JS}</script></body></html>"""


CSS = """
:root{--bg:#fafaf9;--fg:#1c1917;--mut:#78716c;--line:#e7e5e4;--ok:#15803d;--bad:#b91c1c;--card:#fff;--code:#f5f5f4}
@media(prefers-color-scheme:dark){:root{--bg:#1c1917;--fg:#e7e5e4;--mut:#a8a29e;--line:#3f3a36;--ok:#4ade80;--bad:#f87171;--card:#262220;--code:#2e2a27}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg);display:flex}
nav#film{position:sticky;top:0;height:100vh;overflow-y:auto;width:150px;flex:none;border-right:1px solid var(--line);padding:6px}
nav#film a{display:block;position:relative;margin-bottom:4px}nav#film img{width:100%;display:block;border-radius:3px}
nav#film a span{position:absolute;left:3px;bottom:3px;background:#000a;color:#fff;font-size:11px;padding:0 4px;border-radius:3px}
.nlabel{font-size:11px;color:var(--mut);margin-bottom:6px}
main{flex:1;max-width:1100px;padding:16px 24px;min-width:0}
header h1{font-size:20px;margin:0 0 6px}header h1 span{font-size:14px;margin-left:8px}
.ok{color:var(--ok)}.bad{color:var(--bad)}.meta{color:var(--mut);font-size:12px;font-weight:normal;margin-left:10px}
.instr{font-size:15px;font-style:italic}
.turn{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin:12px 0}
.turn h2{font-size:15px;margin:0 0 8px}
details summary{cursor:pointer;color:var(--mut);font-size:12px}
.think div{white-space:pre-wrap;color:var(--mut);font-style:italic;padding:4px 0 4px 10px;border-left:3px solid var(--line)}
.text{white-space:pre-wrap;margin:6px 0}
.code{margin:8px 0}.clabel{font-size:11px;color:var(--mut)}
pre{background:var(--code);padding:8px 10px;border-radius:6px;overflow-x:auto;font:12px/1.4 ui-monospace,monospace;margin:4px 0;white-space:pre-wrap;word-break:break-word}
.result.error>summary{color:var(--bad)}
.kw{color:#7c3aed}.str{color:#b45309}.com{color:var(--mut);font-style:italic}.num{color:#0369a1}
@media(prefers-color-scheme:dark){.kw{color:#c4b5fd}.str{color:#fcd34d}.num{color:#7dd3fc}}
.harness{margin:8px 0;border-left:3px solid var(--line);padding-left:8px}
.hrow{font-size:12px;padding:3px 0;border-bottom:1px dashed var(--line)}
.hrow.bad{color:var(--bad)}.hrow code{color:var(--mut);font-size:11px}
.hmsg{color:var(--mut);margin-left:12px}.hrow.bad .hmsg{color:var(--bad)}
.tag{display:inline-block;font-size:10px;padding:0 5px;border-radius:3px;background:var(--code);margin-right:6px;text-transform:uppercase}
.tag.sim{background:#0369a133}
.frames{display:flex;gap:6px;flex-wrap:wrap}.frames figure{margin:0}.frames img{width:220px;border-radius:4px;display:block;cursor:zoom-in}
.frames figcaption{font-size:11px;color:var(--mut)}
.slabel{font-size:11px;color:var(--mut);margin:8px 0 3px}
.story{background:#0369a110;padding:4px 8px;border-radius:6px;margin-top:8px}
#player{position:fixed;inset:0;background:#000e;display:flex;flex-direction:column;align-items:center;justify-content:center;z-index:9}
#player[hidden]{display:none}#pframes{display:flex;gap:8px}#pframes img{width:min(31vw,512px)}
#pcap{color:#fff;margin:8px}#pclose{margin-top:6px}
img.zoom{position:fixed;inset:0;margin:auto;max-width:95vw;max-height:95vh;width:auto;z-index:10;box-shadow:0 0 0 100vmax #000c;cursor:zoom-out}
"""

JS = r"""
document.querySelectorAll('pre.py').forEach(p=>{let s=p.textContent,o='';
const re=/(#[^\n]*)|("{3}[\s\S]*?"{3}|'{3}[\s\S]*?'{3}|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|\b(def|return|if|elif|else|for|while|in|import|from|as|with|try|except|finally|raise|not|and|or|is|None|True|False|lambda|class|break|continue|pass|print)\b|\b(\d+\.?\d*)\b/g;
let last=0,m;const e=t=>t.replace(/&/g,'&amp;').replace(/</g,'&lt;');
while((m=re.exec(s))){o+=e(s.slice(last,m.index));const c=m[1]?'com':m[2]?'str':m[3]?'kw':'num';o+=`<span class="${c}">${e(m[0])}</span>`;last=re.lastIndex}
p.innerHTML=o+e(s.slice(last))});
document.addEventListener('click',ev=>{const t=ev.target;if(t.tagName==='IMG'&&t.closest('main')){if(t.classList.contains('zoom'))t.classList.remove('zoom');else{document.querySelectorAll('img.zoom').forEach(x=>x.classList.remove('zoom'));t.classList.add('zoom')}}});
document.querySelectorAll('nav#film a').forEach(a=>a.addEventListener('click',e=>{e.preventDefault();document.getElementById(a.dataset.sb).scrollIntoView({behavior:'smooth',block:'center'})}));
let timer=null,i=0;const P=document.getElementById('player');
function show(){const s=SLIDES[i];const n=s.length-2;document.getElementById('pframes').innerHTML=s.slice(0,n).map(u=>`<img src="${u}">`).join('');document.getElementById('pcap').textContent=`frame ${i+1}/${SLIDES.length} · sim step ${s[n]} · ${s[n+1]}  (space: pause, ←/→: step)`}
function tick(){show();i=(i+1)%SLIDES.length}
document.getElementById('play').onclick=()=>{P.hidden=false;i=0;tick();timer=setInterval(tick,700)};
document.getElementById('pclose').onclick=()=>{P.hidden=true;clearInterval(timer);timer=null};
document.addEventListener('keydown',e=>{if(P.hidden)return;if(e.key==='Escape')document.getElementById('pclose').click();
if(e.key===' '){e.preventDefault();if(timer){clearInterval(timer);timer=null}else timer=setInterval(tick,700)}
if(e.key==='ArrowRight'){clearInterval(timer);timer=null;tick()}if(e.key==='ArrowLeft'){clearInterval(timer);timer=null;i=(i-2+SLIDES.length*2)%SLIDES.length;tick()}});
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode_dir", type=Path)
    ap.add_argument("-o", "--out", type=Path, help="default: <episode_dir>/timeline.html")
    ap.add_argument("--embed", action="store_true", help="inline all images (portable single file)")
    a = ap.parse_args()
    ep = a.episode_dir.resolve()
    out = a.out or ep / "timeline.html"
    if not a.embed and out.resolve().parent != ep:
        raise SystemExit("without --embed the HTML must live in the episode dir (relative image paths)")
    out.write_text(build(ep, a.embed), encoding="utf-8")
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
