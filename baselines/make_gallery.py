#!/usr/bin/env python
"""Build a self-contained, offline-openable HTML gallery from a run's manifest.csv.

Reads  baselines/outputs/<run_id>/manifest.csv  and writes  gallery.html  next to
it. All asset references (videos, frames) are relative to the html file, so the
page opens by double-clicking with no server and no network.

No external CDNs, no browser-storage APIs. Pure inline CSS/JS + native <video>/<img>.

Usage:
    python make_gallery.py                       # default run_id below
    python make_gallery.py --run-id wan2.2_t2v-A14B
"""
import argparse
import csv
import html
import os
import re
from collections import defaultdict

# ----------------------------------------------------------------- axis metadata
# Canonical display order + human labels/blurbs. Unknown groups fall back to alpha
# order and a generic label, so the generator keeps working as axes are added.
GROUP_ORDER = [
    "A_motion", "B_count", "C_action", "D_background",
    "E_camera", "F_style", "combined", "duration", "param",
]
GROUP_META = {
    "A_motion":     ("A · Motion intensity", "Action slot swept static → extreme. Tests motion coherence as dynamics increase."),
    "B_count":      ("B · Subject count", "Empty scene → single anchor → pairs → group → crowd. Tests how subject count erodes fidelity."),
    "C_action":     ("C · Action complexity", "Motionless → simple → compound → multi-step. Tests prompt adherence over an action sequence."),
    "D_background": ("D · Background complexity", "Plain studio → cluttered → dynamic. Tests stability against busy/animated backgrounds."),
    "E_camera":     ("E · Camera motion", "Static → pan → dolly → tracking → orbit. Tests camera control + geometric consistency."),
    "F_style":      ("F · Visual style", "Photoreal → cinematic → anime → Pixar. Tests style adherence."),
    "combined":     ("H · Combined stress", "Several hard axes at once (multi-subject + action + camera + busy scene)."),
    "duration":     ("G · Duration sweep", "Two prompts (low- and high-motion) at every supported length, plus 121f beyond the trained 81f max. Read left→right for degradation onset."),
    "param":        ("Parameter sub-sweep", "On B1 (anchor) and A3 (running): vary steps {20,40,60} and guidance {2.0, default, 6.0}, one knob at a time."),
}

# variance subset is detected automatically (a variant with >1 seed), but we label it.


def natural_key(s):
    """Sort key that orders f17 < f33 < f121 and steps20 < steps60 correctly."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def fnum(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def fmt_dur(seconds):
    s = int(round(seconds))
    m, s = divmod(s, 60)
    return f"{m}m{s:02d}s" if m else f"{s}s"


def load_rows(manifest_path, gallery_dir):
    rows = []
    for r in csv.DictReader(open(manifest_path)):
        mp4 = r.get("mp4_path", "")
        case_dir = os.path.basename(os.path.dirname(mp4)) if mp4 else r["case_id"]
        r["_dir"] = case_dir
        r["_video_rel"] = f"{case_dir}/video.mp4"
        r["_frames"] = {}
        for which in ("first", "mid", "last"):
            rel = f"{case_dir}/frames/{which}.png"
            if os.path.exists(os.path.join(gallery_dir, rel)):
                r["_frames"][which] = rel
        r["_gen"] = fnum(r.get("gen_seconds"))
        r["_vram"] = fnum(r.get("peak_vram_gb"))
        r["_frame_num"] = int(fnum(r.get("frame_num")))
        r["_fps"] = int(fnum(r.get("fps"), 16))
        rows.append(r)
    return rows


# --------------------------------------------------------------------- rendering
def esc(x):
    return html.escape(str(x if x is not None else ""))


def render_clip(r, seed_label=None):
    """One playable clip: poster=first frame, native controls, + a frame-strip
    toggle revealing first/mid/last side by side (the quick read on drift)."""
    vid = esc(r["_video_rel"])
    poster = esc(r["_frames"].get("first", ""))
    strip = ""
    if r["_frames"]:
        cells = []
        for which in ("first", "mid", "last"):
            if which in r["_frames"]:
                cells.append(
                    f'<figure><img loading="lazy" src="{esc(r["_frames"][which])}" alt="{which}">'
                    f'<figcaption>{which}</figcaption></figure>'
                )
        strip = f'<div class="strip">{"".join(cells)}</div>'
    seed_badge = f'<span class="seedbadge">seed {esc(seed_label)}</span>' if seed_label is not None else ""
    # per-clip per-seed numbers (relevant for the variance side-by-side)
    sub = ""
    if seed_label is not None:
        sub = (f'<div class="clipmeta">{seed_badge}'
               f'<span>{fmt_dur(r["_gen"])}</span><span>{r["_vram"]:.1f} GB</span></div>')
    return (
        f'<div class="clip" data-gentime="{r["_gen"]}" data-vram="{r["_vram"]}">'
        f'<video preload="none" loop muted controls playsinline poster="{poster}"'
        f' src="{vid}"></video>'
        f'{strip}'
        f'<button type="button" class="ftoggle" onclick="toggleFrames(this)">▦ frames</button>'
        f'{sub}'
        f'</div>'
    )


def render_cell(variant, clips, order_idx):
    """A cell = all rows sharing a variant. 1 clip normally; 3 (seeds) for variance."""
    is_var = len(clips) > 1
    rep = clips[0]  # representative row for shared params + sort keys
    title = esc(variant)
    if is_var:
        title += f' <span class="vartag">×{len(clips)} seeds</span>'

    # shared param line (these are identical across the seeds of a variance cell)
    params = (
        f'<span><b>steps</b> {esc(rep.get("steps"))}</span>'
        f'<span><b>guidance</b> {esc(rep.get("guide_scale"))}</span>'
        f'<span><b>res</b> {esc(rep.get("width"))}×{esc(rep.get("height"))}</span>'
        f'<span><b>frames</b> {rep["_frame_num"]}</span>'
        f'<span><b>fps</b> {rep["_fps"]}</span>'
        f'<span><b>dur</b> {rep["_frame_num"]/max(rep["_fps"],1):.1f}s</span>'
    )
    if not is_var:
        params = (f'<span><b>seed</b> {esc(rep.get("seed"))}</span>' + params +
                  f'<span><b>gen</b> {fmt_dur(rep["_gen"])}</span>'
                  f'<span><b>VRAM</b> {rep["_vram"]:.1f} GB</span>')

    if is_var:
        clips_sorted = sorted(clips, key=lambda r: natural_key(str(r.get("seed"))))
        clips_html = "".join(render_clip(r, seed_label=r.get("seed")) for r in clips_sorted)
        clips_block = f'<div class="clips var">{clips_html}</div>'
    else:
        clips_block = f'<div class="clips">{render_clip(rep)}</div>'

    return (
        f'<div class="cell" data-order="{order_idx}" '
        f'data-gentime="{rep["_gen"]}" data-vram="{rep["_vram"]}">'
        f'<div class="cell-head"><span class="variant">{title}</span></div>'
        f'<div class="prompt">{esc(rep.get("prompt"))}</div>'
        f'<div class="params">{params}</div>'
        f'{clips_block}'
        f'</div>'
    )


def render_section(group, rows):
    label, blurb = GROUP_META.get(group, (group, ""))
    # group rows by variant (collapses seeds), order variants naturally
    by_variant = defaultdict(list)
    for r in rows:
        by_variant[r["variant"]].append(r)
    variants = sorted(by_variant.keys(), key=natural_key)
    cells = "".join(render_cell(v, by_variant[v], i) for i, v in enumerate(variants))
    return (
        f'<section class="axis" data-group="{esc(group)}">'
        f'<h2>{esc(label)} <span class="count">{len(rows)} clips</span></h2>'
        f'<p class="blurb">{esc(blurb)}</p>'
        f'<div class="grid">{cells}</div>'
        f'</section>'
    )


def render_summary(groups):
    head = ("<tr><th>Axis</th><th>Cases</th><th>Clips</th><th>Avg gen</th>"
            "<th>Avg VRAM</th><th>Max duration generated</th></tr>")
    body = []
    tot_clips = tot_cases = 0
    gen_all = 0.0
    max_f_all = 0
    for g in groups:
        rows = groups[g]
        n_clips = len(rows)
        n_cases = len({r["variant"] for r in rows})
        avg_gen = sum(r["_gen"] for r in rows) / n_clips
        avg_vram = sum(r["_vram"] for r in rows) / n_clips
        max_f = max(r["_frame_num"] for r in rows)
        max_fps = max(r["_fps"] for r in rows)
        label = GROUP_META.get(g, (g, ""))[0]
        body.append(
            f'<tr><td><a href="#{esc(g)}">{esc(label)}</a></td><td>{n_cases}</td>'
            f'<td>{n_clips}</td><td>{fmt_dur(avg_gen)}</td><td>{avg_vram:.1f} GB</td>'
            f'<td>{max_f}f &nbsp;(~{max_f/max(max_fps,1):.1f}s)</td></tr>'
        )
        tot_clips += n_clips
        tot_cases += n_cases
        gen_all += sum(r["_gen"] for r in rows)
        max_f_all = max(max_f_all, max_f)
    avg_gen_all = gen_all / tot_clips if tot_clips else 0
    # overall avg vram across all clips
    all_rows = [r for g in groups for r in groups[g]]
    avg_vram_all = sum(r["_vram"] for r in all_rows) / len(all_rows)
    max_fps_all = max(r["_fps"] for r in all_rows)
    body.append(
        f'<tr class="total"><td>TOTAL</td><td>{tot_cases}</td><td>{tot_clips}</td>'
        f'<td>{fmt_dur(avg_gen_all)}</td><td>{avg_vram_all:.1f} GB</td>'
        f'<td>{max_f_all}f &nbsp;(~{max_f_all/max(max_fps_all,1):.1f}s)</td></tr>'
    )
    return f'<table class="summary"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>'


CSS = """
:root{--bg:#0e1116;--panel:#171b22;--panel2:#1e242d;--bd:#2a313c;--fg:#e6e9ee;
--mut:#9aa4b2;--accent:#5aa9ff;--good:#56d364;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
header.top{padding:20px 24px;border-bottom:1px solid var(--bd);background:var(--panel)}
header.top h1{margin:0 0 4px;font-size:20px}
header.top .meta{color:var(--mut);font-size:13px}
.wrap{max-width:1500px;margin:0 auto;padding:20px 24px 80px}
table.summary{border-collapse:collapse;width:100%;margin:8px 0 4px;font-size:13px}
table.summary th,table.summary td{border:1px solid var(--bd);padding:6px 10px;text-align:left}
table.summary th{background:var(--panel2);color:var(--mut);font-weight:600}
table.summary tr.total td{background:var(--panel2);font-weight:700}
.bar{position:sticky;top:0;z-index:5;display:flex;flex-wrap:wrap;gap:16px;align-items:center;
background:var(--panel);border:1px solid var(--bd);border-radius:10px;padding:10px 14px;margin:16px 0 24px}
.bar label{color:var(--mut);font-size:13px;margin-right:6px}
.bar select{background:var(--panel2);color:var(--fg);border:1px solid var(--bd);
border-radius:6px;padding:5px 8px;font-size:13px}
.bar .chk{display:flex;align-items:center;gap:6px;color:var(--mut);font-size:13px;cursor:pointer}
section.axis{margin:0 0 40px}
section.axis h2{font-size:17px;margin:0 0 2px;scroll-margin-top:70px}
section.axis h2 .count{color:var(--mut);font-weight:400;font-size:13px;margin-left:8px}
.blurb{color:var(--mut);margin:0 0 14px;max-width:900px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:16px;align-items:start}
.cell{background:var(--panel);border:1px solid var(--bd);border-radius:10px;padding:12px;display:flex;flex-direction:column;gap:8px}
.cell-head{display:flex;justify-content:space-between;align-items:center}
.variant{font-weight:700;font-size:14px}
.vartag{color:var(--good);font-weight:600;font-size:12px}
.prompt{color:var(--fg);font-size:12.5px;background:var(--panel2);border:1px solid var(--bd);
border-radius:6px;padding:7px 9px;max-height:none}
.params{display:flex;flex-wrap:wrap;gap:5px 10px;color:var(--mut);font-size:12px}
.params b{color:var(--fg);font-weight:600}
.clips{display:grid;grid-template-columns:1fr;gap:8px}
.clips.var{grid-template-columns:repeat(3,1fr)}
.clip{position:relative;background:#000;border-radius:6px;overflow:hidden;border:1px solid var(--bd)}
.clip video{display:block;width:100%;height:auto;background:#000}
.clip .strip{display:none;grid-template-columns:repeat(3,1fr);gap:2px;background:#000}
.clip.show-frames .strip{display:grid}
.clip.show-frames video{display:none}
body.force-frames .clip .strip{display:grid}
body.force-frames .clip video{display:none}
.strip figure{margin:0;position:relative}
.strip img{display:block;width:100%;height:auto}
.strip figcaption{position:absolute;bottom:2px;left:2px;font-size:10px;color:#fff;
background:rgba(0,0,0,.6);padding:0 4px;border-radius:3px}
.ftoggle{position:absolute;top:6px;right:6px;z-index:2;font-size:11px;cursor:pointer;
background:rgba(20,24,30,.85);color:var(--fg);border:1px solid var(--bd);border-radius:5px;padding:2px 7px}
.ftoggle:hover{border-color:var(--accent)}
.clipmeta{display:flex;gap:8px;justify-content:center;padding:4px;font-size:11px;color:var(--mut)}
.seedbadge{color:var(--accent);font-weight:600}
"""

JS = """
function filterAxis(sel){
  var v=sel.value;
  document.querySelectorAll('section.axis').forEach(function(s){
    s.style.display=(v==='all'||s.dataset.group===v)?'':'none';
  });
}
function sortCells(sel){
  var mode=sel.value;
  document.querySelectorAll('.grid').forEach(function(g){
    var cells=Array.prototype.slice.call(g.querySelectorAll(':scope > .cell'));
    cells.sort(function(a,b){
      if(mode==='order') return (+a.dataset.order)-(+b.dataset.order);
      var ka=+a.dataset[mode.indexOf('vram')>=0?'vram':'gentime'];
      var kb=+b.dataset[mode.indexOf('vram')>=0?'vram':'gentime'];
      return mode.indexOf('desc')>=0 ? kb-ka : ka-kb;
    });
    cells.forEach(function(c){g.appendChild(c);});
  });
}
function toggleFrames(btn){
  var clip=btn.closest('.clip');
  clip.classList.toggle('show-frames');
  var on=clip.classList.contains('show-frames');
  btn.textContent= on?'▶ video':'▦ frames';
  var v=clip.querySelector('video');
  if(on && v){v.pause();}
}
function toggleAllFrames(cb){
  document.body.classList.toggle('force-frames',cb.checked);
  if(cb.checked){document.querySelectorAll('.clip video').forEach(function(v){v.pause();});}
}
"""


def build_html(run_id, rows):
    # group + order
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    ordered = [g for g in GROUP_ORDER if g in groups] + \
              sorted(g for g in groups if g not in GROUP_ORDER)
    groups_ordered = {g: groups[g] for g in ordered}

    rep = rows[0]
    commits = sorted({r.get("code_commit", "") for r in rows})
    times = sorted(r.get("timestamp", "") for r in rows if r.get("timestamp"))
    span = f"{times[0]} → {times[-1]}" if times else ""

    axis_opts = "".join(
        f'<option value="{esc(g)}">{esc(GROUP_META.get(g,(g,))[0])}</option>'
        for g in ordered
    )
    summary = render_summary(groups_ordered)
    sections = "".join(
        f'<a id="{esc(g)}"></a>' + render_section(g, groups_ordered[g]) for g in ordered
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Baseline gallery — {esc(run_id)}</title>
<style>{CSS}</style></head>
<body>
<header class="top">
  <h1>Phase 1 baseline gallery — <code>{esc(run_id)}</code></h1>
  <div class="meta">model <b>{esc(rep.get('model'))}</b> / variant <b>{esc(rep.get('variant_ckpt'))}</b>
   &nbsp;·&nbsp; {len(rows)} clips, {len({r['variant'] for r in rows})} cases across {len(ordered)} axes
   &nbsp;·&nbsp; code {esc(', '.join(c for c in commits if c))}
   &nbsp;·&nbsp; generated {esc(span)}</div>
  <div class="meta">Anchor character held fixed across most cases: <i>a woman with curly red hair wearing a bright yellow raincoat</i>.
   Research lens: intra-shot identity stability · motion coherence · prompt adherence · max usable duration.</div>
</header>
<div class="wrap">
  {summary}
  <div class="bar">
    <span><label>Axis</label>
      <select onchange="filterAxis(this)">
        <option value="all">All axes</option>{axis_opts}
      </select></span>
    <span><label>Sort cells</label>
      <select onchange="sortCells(this)">
        <option value="order">Matrix order (default)</option>
        <option value="gentime_desc">Gen time ↓ (slowest first)</option>
        <option value="gentime_asc">Gen time ↑ (fastest first)</option>
        <option value="vram_desc">Peak VRAM ↓</option>
        <option value="vram_asc">Peak VRAM ↑</option>
      </select></span>
    <label class="chk"><input type="checkbox" onchange="toggleAllFrames(this)"> Show all frame strips (first · mid · last)</label>
    <span style="color:var(--mut);font-size:12px">Sort/VRAM keys use the seed-42 clip for variance cells.</span>
  </div>
  {sections}
</div>
<script>{JS}</script>
</body></html>
"""


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="wan2.2_t2v-A14B")
    ap.add_argument("--outputs-root", default=os.path.join(here, "outputs"))
    args = ap.parse_args()

    gallery_dir = os.path.join(args.outputs_root, args.run_id)
    manifest = os.path.join(gallery_dir, "manifest.csv")
    if not os.path.exists(manifest):
        raise SystemExit(f"no manifest at {manifest}")

    rows = load_rows(manifest, gallery_dir)
    html_str = build_html(args.run_id, rows)
    out = os.path.join(gallery_dir, "gallery.html")
    with open(out, "w") as f:
        f.write(html_str)
    print(f"wrote {out}  ({len(rows)} clips, {len({r['variant'] for r in rows})} cases)")


if __name__ == "__main__":
    main()
