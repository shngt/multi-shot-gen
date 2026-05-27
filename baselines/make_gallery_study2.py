#!/usr/bin/env python
"""Study 2 gallery: identity metrics layered onto the offline video gallery.

Self-contained, opens locally (relative assets), no browser-storage / no CDN.
Reads manifest.csv + per-clip metrics.json + crossseed.json from the run dir.

  python make_gallery_study2.py            # -> outputs/<run_id>/gallery.html
"""
import argparse
import csv
import html
import json
import os

REDHEAD_CROSSSEED = 0.343   # Study 1 B1_anchor trio (for the comparison panel)
SAME_PERSON = 0.5           # approx ArcFace same-person threshold (reference line)


def esc(x):
    return html.escape(str(x if x is not None else ""))


def num(x, d="—"):
    try:
        return f"{float(x):.2f}"
    except (TypeError, ValueError):
        return d


def sparkline(series, w=140, h=30, thresh=SAME_PERSON):
    """Inline SVG sparkline of a 0..1 cosine series with a same-person threshold line."""
    if not series:
        return '<span class="mut">no face series</span>'
    n = len(series)
    pts = " ".join(f"{(i/(max(n-1,1)))*w:.1f},{h-(max(0,min(1,v)))*h:.1f}" for i, v in enumerate(series))
    ty = h - thresh * h
    return (f'<svg class="spark" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<line x1="0" y1="{ty:.1f}" x2="{w}" y2="{ty:.1f}" class="thr"/>'
            f'<polyline points="{pts}"/></svg>')


def load(run_dir):
    rows = list(csv.DictReader(open(os.path.join(run_dir, "manifest.csv"))))
    metrics = {}
    for r in rows:
        mp = os.path.join(run_dir, r["case_id"], "metrics.json")
        if os.path.exists(mp):
            metrics[r["case_id"]] = json.load(open(mp))
    cs = {}
    csp = os.path.join(run_dir, "crossseed.json")
    if os.path.exists(csp):
        cs = json.load(open(csp))
    return rows, metrics, cs


def vid_cell(r, m, run_dir):
    cid = r["case_id"]
    rel = f"{cid}/video.mp4"
    poster = f"{cid}/frames/first.png"
    spark = sparkline(m.get("ref_fidelity_series", [])) if m else ""
    reffid = (f'ref-fid <b>{num(m.get("ref_fidelity_mean"))}</b>'
              f'<span class="mut">±{num(m.get("ref_fidelity_std"),"")}</span>' if m and "ref_fidelity_mean" in m else "")
    intra = f'intra <b>{num(m.get("intra_clip_stability"))}</b>' if m else ""
    detect = f'detect {num(m.get("face_detect_rate"))}' if m else ""
    return (
        f'<div class="cell">'
        f'<div class="cap">{esc(cid)}</div>'
        f'<video preload="none" loop muted controls playsinline poster="{esc(poster)}" src="{esc(rel)}"></video>'
        f'<div class="metr">{reffid} &nbsp; {intra} &nbsp; {detect}</div>'
        f'<div class="metr">{spark} <span class="mut">ref-fidelity / frame (line=0.5 same-person)</span></div>'
        f'<div class="prompt">{esc(r.get("prompt"))}</div>'
        f'</div>'
    )


def prompt_line(prompts, cid):
    p = prompts.get(cid)
    return f'<div class="prompt">{esc(p)}</div>' if p else ""


def variance_panel(base, seeds_present, metrics, cs, run_dir, title, prompts):
    rec = cs.get(base, {})
    xs = rec.get("cross_seed_cos_mean")
    flag = "bad" if (xs is not None and xs < SAME_PERSON) else "ok"
    cells = []
    for s in ("42", "1234", "7"):
        cid = f"{base}.s{s}"
        if cid not in seeds_present:
            continue
        m = metrics.get(cid, {})
        vr = rec.get("per_seed_vs_ref", {}).get(s)
        cells.append(
            f'<div class="vcell"><div class="cap">seed {s}</div>'
            f'<video preload="none" loop muted controls playsinline poster="{esc(cid)}/frames/first.png" src="{esc(cid)}/video.mp4"></video>'
            f'<div class="metr">vs-ref <b>{num(vr)}</b></div></div>')
    return (
        f'<div class="panel"><h3>{esc(title)} '
        f'<span class="score {flag}">cross-seed face cosine = {num(xs)}</span>'
        f'<span class="mut"> (Study 1 redhead = {REDHEAD_CROSSSEED}; same-person ≳0.5)</span></h3>'
        f'{prompt_line(prompts, base + ".s42")}'
        f'<div class="vrow">{"".join(cells)}</div></div>'
    )


def hb_panel(metrics, run_dir, prompts):
    cells = []
    for s in ("42", "1234", "7"):
        cid = f"stress.HB_similar_men.s{s}"
        m = metrics.get(cid, {})
        b = m.get("between_identity_cos_mean")
        flag = "bad" if (b is not None and b >= 0.45) else "ok"
        cov = f'{m.get("frames_with_expected_count","?")}/{m.get("n_frames","?")} frames w/2'
        cells.append(
            f'<div class="vcell"><div class="cap">seed {s}</div>'
            f'<video preload="none" loop muted controls playsinline poster="{esc(cid)}/frames/first.png" src="{esc(cid)}/video.mp4"></video>'
            f'<div class="metr"><span class="score {flag}">between-id {num(b)}</span></div>'
            f'<div class="metr mut">within-id {num(m.get("within_identity_mean"))} · {cov}</div></div>')
    return (
        f'<div class="panel"><h3>HB — individuation of two similar men '
        f'<span class="mut">(low separation = high between-id = swap risk; flagged red ≥0.45)</span></h3>'
        f'{prompt_line(prompts, "stress.HB_similar_men.s42")}'
        f'<div class="vrow">{"".join(cells)}</div></div>'
    )


def ha_panel(metrics, run_dir, prompts):
    cells = []
    for s in ("42", "1234", "7"):
        cid = f"stress.HA_prop_handoff.s{s}"
        m = metrics.get(cid, {})
        prop = m.get("prop", {})
        sheet = f"_review/{cid}_prop_contactsheet.png"
        sheet_rel = sheet if os.path.exists(os.path.join(run_dir, sheet)) else None
        cov = f'{m.get("faces_per_frame_mean","?")} faces/frame ({m.get("frames_with_expected_count","?")}/{m.get("n_frames","?")} w/2 → 2nd face dodged)'
        img = f'<img loading="lazy" class="sheet" src="{esc(sheet_rel)}">' if sheet_rel else ""
        cells.append(
            f'<div class="vcell"><div class="cap">seed {s}</div>'
            f'<video preload="none" loop muted controls playsinline poster="{esc(cid)}/frames/first.png" src="{esc(cid)}/video.mp4"></video>'
            f'<div class="metr">red book: rate <b>{num(prop.get("red_detect_rate"))}</b>, '
            f'CLIP consist <b>{num(prop.get("prop_clip_consistency"))}</b> '
            f'<span class="badge">LOW-CONF / manual</span></div>'
            f'<div class="metr mut">{cov}</div>{img}</div>')
    return (
        f'<div class="panel"><h3>HA — two-face handoff + red-book prop</h3>'
        f'{prompt_line(prompts, "stress.HA_prop_handoff.s42")}'
        f'<div class="vrow">{"".join(cells)}</div></div>'
    )


def hc_panel(metrics, run_dir, prompts):
    cid = "stress.HC_occlusion"
    m = metrics.get(cid, {})
    surv = m.get("occlusion_survival_cos")
    flag = "bad" if (surv is not None and surv < SAME_PERSON) else "ok"
    before = f"{cid}/frames_dense/f_001.png"
    after = f"{cid}/frames_dense/f_016.png"
    def img(p, lab):
        return (f'<figure><img loading="lazy" src="{esc(p)}"><figcaption>{lab}</figcaption></figure>'
                if os.path.exists(os.path.join(run_dir, p)) else "")
    return (
        f'<div class="panel"><h3>HC — occlusion (pillar) '
        f'<span class="badge">INCONCLUSIVE — occlusion not staged</span></h3>'
        f'{prompt_line(prompts, cid)}'
        f'<p class="mut">The model started the subject already hidden and just had him <b>emerge</b> (it would not '
        f'walk him behind the pillar — centering bias), so there is no pre-occlusion reference. The '
        f'early-emergence↔settled cosine ({num(surv)}) does <b>not</b> validly measure occlusion survival.</p>'
        f'<div class="vrow"><div class="vcell">'
        f'<video preload="none" loop muted controls playsinline poster="{esc(cid)}/frames/first.png" src="{esc(cid)}/video.mp4"></video>'
        f'<div class="metr mut">early-emergence↔settled cosine = {num(surv)} (not a survival metric); detect {num(m.get("face_detect_rate"))}</div></div>'
        f'<div class="strip">{img(before,"frame 1 (already hidden)")}{img(after,"settled (emerged)")}</div>'
        f'</div></div>'
    )


def facing_panel(metrics, prompts, run_dir):
    cells = []
    for cid, scene in [("facing.FC_groupphoto", "group photo"),
                       ("facing.FA_jog", "jogging toward camera"),
                       ("facing.FB_brunch", "brunch in a row")]:
        m = metrics.get(cid, {})
        fpf = m.get("faces_per_frame_mean")
        full = m.get("frames_with_expected_count")
        nfr = m.get("n_frames")
        flag = "ok" if (fpf is not None and fpf >= 2.7) else "bad"
        cells.append(
            f'<div class="vcell"><div class="cap">{esc(scene)}</div>'
            f'<video preload="none" loop muted controls playsinline poster="{esc(cid)}/frames/first.png" src="{esc(cid)}/video.mp4"></video>'
            f'<div class="metr"><span class="score {flag}">{num(fpf)} faces/frame</span> '
            f'<span class="mut">({full}/{nfr} w/3; between-id {num(m.get("between_identity_cos_mean"))})</span></div>'
            f'{prompt_line(prompts, cid)}</div>')
    return (
        f'<div class="panel"><h2>Follow-up — face serialization is staging, not a hard cap</h2>'
        f'<p class="mut">3-person scenes whose <b>geometry</b> faces the camera (no face-instruction). '
        f'vs HD meeting = 1.2 faces/frame, never 3. Camera-facing blocking → 3 simultaneous distinct faces; '
        f'table geometry (brunch) still serializes.</p>'
        f'<div class="vrow">{"".join(cells)}</div></div>'
    )


def summary_panel(cs, metrics):
    a = cs.get("variance.anchor2_static", {}).get("cross_seed_cos_mean")
    return (
        f'<div class="panel hero"><h2>Study 1 (redhead) vs Study 2 (man in grey) — the face channel</h2>'
        f'<table class="sum"><tr><th></th><th>cross-seed face cosine</th><th>identity carried by</th><th>verdict</th></tr>'
        f'<tr><td>Study 1 — redhead in raincoat</td><td>{REDHEAD_CROSSSEED}</td><td>loud costume (held) + face (drifts)</td><td>coarse-robust, face-fragile</td></tr>'
        f'<tr><td>Study 2 — man in grey</td><td><b>{num(a)}</b></td><td>plain wardrobe; face is the only cue</td><td><b>face even more fragile</b></td></tr>'
        f'<tr><td class="mut">same-person reference</td><td class="mut">≳0.50</td><td></td><td></td></tr></table>'
        f'<p class="mut">Both far below same-person → the "same" character renders as different people across seeds. '
        f'Removing the costume did not lower coarse stability; it exposed the fragile face channel.</p></div>'
    )


CSS = """
:root{--bg:#0e1116;--panel:#171b22;--p2:#1e242d;--bd:#2a313c;--fg:#e6e9ee;--mut:#9aa4b2;--acc:#5aa9ff;--good:#56d364;--bad:#ff6b6b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,Segoe UI,Roboto,Arial,sans-serif}
.wrap{max-width:1500px;margin:0 auto;padding:20px 24px 80px}
header{padding:18px 24px;border-bottom:1px solid var(--bd);background:var(--panel)}
header h1{margin:0 0 4px;font-size:19px}.mut{color:var(--mut)}
h2{font-size:17px;margin:18px 0 8px}h3{font-size:15px;margin:14px 0 8px}
.panel{background:var(--panel);border:1px solid var(--bd);border-radius:10px;padding:14px;margin:16px 0}
.panel.hero{background:linear-gradient(180deg,#1b2230,#171b22)}
.vrow{display:flex;flex-wrap:wrap;gap:14px}
.vcell{flex:1 1 300px;max-width:420px;background:var(--p2);border:1px solid var(--bd);border-radius:8px;padding:8px}
.cell{background:var(--p2);border:1px solid var(--bd);border-radius:8px;padding:10px;display:flex;flex-direction:column;gap:6px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:14px}
video{width:100%;height:auto;display:block;background:#000;border-radius:6px}
.cap{font-weight:700;font-size:12.5px}
.metr{font-size:12px;color:var(--mut)}.metr b{color:var(--fg)}
.prompt{font-size:11.5px;color:var(--fg);background:var(--bg);border:1px solid var(--bd);border-radius:5px;padding:6px}
.spark{vertical-align:middle}.spark polyline{fill:none;stroke:var(--acc);stroke-width:1.5}
.spark .thr{stroke:var(--bad);stroke-dasharray:3 3;stroke-width:1}
.score{font-weight:700;padding:1px 7px;border-radius:5px}
.score.ok{color:#04210c;background:var(--good)}.score.bad{color:#2a0606;background:var(--bad)}
.badge{font-size:10px;color:#2a0606;background:#e0b341;padding:1px 5px;border-radius:4px;font-weight:700}
.sheet{width:100%;border:1px solid var(--bd);border-radius:5px;margin-top:6px}
.strip{display:flex;gap:6px;align-items:flex-start}.strip figure{margin:0}.strip img{width:240px;border:1px solid var(--bd);border-radius:5px}
.strip figcaption{font-size:11px;color:var(--mut)}
table.sum{border-collapse:collapse;width:100%;font-size:13px}table.sum th,table.sum td{border:1px solid var(--bd);padding:6px 10px;text-align:left}table.sum th{background:var(--p2);color:var(--mut)}
"""


def build(run_id, run_dir):
    rows, metrics, cs = load(run_dir)
    present = {r["case_id"] for r in rows}
    by = {r["case_id"]: r for r in rows}
    prompts = {r["case_id"]: r.get("prompt") for r in rows}

    def cells_for(prefixes):
        out = []
        for r in rows:
            if any(r["case_id"].startswith(p) for p in prefixes):
                out.append(vid_cell(r, metrics.get(r["case_id"], {}), run_dir))
        return "".join(out)

    singles = cells_for(["ref.", "single.", "drift."])
    he = cells_for(["stress.HE_lighting"])
    hd = cells_for(["stress.HD_three_person"])

    body = [
        summary_panel(cs, metrics),
        variance_panel("variance.anchor2_static", present, metrics, cs, run_dir,
                       "anchor2 cross-seed identity (same prompt, 3 seeds)", prompts),
        f'<h2>Single-anchor baselines &amp; drift</h2><div class="grid">{singles}</div>',
        ha_panel(metrics, run_dir, prompts),
        hb_panel(metrics, run_dir, prompts),
        hc_panel(metrics, run_dir, prompts),
        f'<h2>HD — three-person meeting (faces serialized, never 3)</h2><div class="grid">{hd}</div>',
        facing_panel(metrics, prompts, run_dir),
        f'<h2>HE — lighting on identity (3 seeds)</h2><div class="grid">{he}</div>',
    ]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Study 2 gallery — {esc(run_id)}</title><style>{CSS}</style></head>
<body><header><h1>Wan2.2 Study 2 — face-channel &amp; 2–3-person interaction — <code>{esc(run_id)}</code></h1>
<div class="mut">ArcFace identity metrics over generated clips · same-person reference ≳0.5 · drift check bit-identical (env stable)</div></header>
<div class="wrap">{''.join(body)}</div></body></html>"""


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="wan2.2_t2v-A14B_study2")
    ap.add_argument("--outputs-root", default=os.path.join(here, "outputs"))
    args = ap.parse_args()
    run_dir = os.path.join(args.outputs_root, args.run_id)
    out = os.path.join(run_dir, "gallery.html")
    with open(out, "w") as f:
        f.write(build(args.run_id, run_dir))
    print("wrote", out)


if __name__ == "__main__":
    main()
