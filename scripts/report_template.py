"""Self-contained HTML report for a trial-log analysis. Inline SVG, no libraries."""

import datetime
import html
import json

import numpy as np

INK = {"primary": ("#0b0b0b", "#ffffff"),
       "secondary": ("#52514e", "#c3c2b7"),
       "muted": ("#78766f", "#908e84"),
       "surface": ("#fcfcfb", "#1a1a19"),
       "panel": ("#ffffff", "#232322"),
       "grid": ("#e6e5e1", "#34332f"),
       "axis": ("#b9b7b0", "#55544e")}


def _css(series):
    def block(i):
        v = [f"--{k}: {p[i]};" for k, p in INK.items()]
        v += [f"--series-{n+1}: {s[i]};" for n, s in enumerate(series)]
        return "\n      ".join(v)
    return f""":root {{
      color-scheme: light;
      {block(0)}
    }}
    @media (prefers-color-scheme: dark) {{
      :root:not([data-theme="light"]) {{
        color-scheme: dark;
        {block(1)}
      }}
    }}
    :root[data-theme="dark"] {{
      color-scheme: dark;
      {block(1)}
    }}"""


def _scale(lo, hi, a, b):
    span = (hi - lo) or 1.0
    return lambda v: a + (v - lo) / span * (b - a)


def _nice(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min([s for s in (1, 2, 2.5, 5, 10) if s * mag >= raw] or [10]) * mag
    return np.arange(np.floor(lo / step) * step, hi + step * 0.5, step)


def scatter_vs_truth(recs, W=620, H=460):
    """Each demo's final cube position error about the goal. Goal is the origin."""
    m = dict(l=62, r=22, t=18, b=48)
    xs = [r["err_tx_mm"] for r in recs]
    ys = [r["err_ty_mm"] for r in recs]
    lim = max(0.6, max(abs(v) for v in xs + ys) * 1.35)
    sx = _scale(-lim, lim, m["l"], W - m["r"])
    sy = _scale(-lim, lim, H - m["b"], m["t"])
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Final position error of each '
         f'demo about the taught goal">']
    for t in _nice(-lim, lim):
        if abs(t) < 1e-9:
            continue
        o.append(f'<line x1="{sx(t):.1f}" y1="{m["t"]}" x2="{sx(t):.1f}" y2="{H-m["b"]}" '
                 f'stroke="var(--grid)" stroke-width="1"/>')
        o.append(f'<line x1="{m["l"]}" y1="{sy(t):.1f}" x2="{W-m["r"]}" y2="{sy(t):.1f}" '
                 f'stroke="var(--grid)" stroke-width="1"/>')
        o.append(f'<text x="{sx(t):.1f}" y="{H-m["b"]+18}" text-anchor="middle" '
                 f'font-size="11" fill="var(--muted)">{t:g}</text>')
        o.append(f'<text x="{m["l"]-9}" y="{sy(t)+4:.1f}" text-anchor="end" '
                 f'font-size="11" fill="var(--muted)">{t:g}</text>')
    for ring in ((0.5, 1.0) if lim < 1.6 else (1, 2)):
        if ring < lim:
            o.append(f'<circle cx="{sx(0):.1f}" cy="{sy(0):.1f}" '
                     f'r="{abs(sx(ring)-sx(0)):.1f}" fill="none" stroke="var(--axis)" '
                     f'stroke-width="1" stroke-dasharray="3 4"/>')
            o.append(f'<text x="{sx(0)+abs(sx(ring)-sx(0))-4:.1f}" y="{sy(0)-5:.1f}" '
                     f'text-anchor="end" font-size="10" fill="var(--muted)">{ring:g} mm</text>')
    o.append(f'<line x1="{m["l"]}" y1="{sy(0):.1f}" x2="{W-m["r"]}" y2="{sy(0):.1f}" '
             f'stroke="var(--axis)" stroke-width="2"/>')
    o.append(f'<line x1="{sx(0):.1f}" y1="{m["t"]}" x2="{sx(0):.1f}" y2="{H-m["b"]}" '
             f'stroke="var(--axis)" stroke-width="2"/>')
    o.append(f'<text x="{sx(0)+7:.1f}" y="{m["t"]+13}" font-size="11" '
             f'fill="var(--secondary)" font-weight="600">ground truth</text>')
    for r in recs:
        cx, cy = sx(r["err_tx_mm"]), sy(r["err_ty_mm"])
        tip = (f'trial {r["trial"]}  x {r["err_tx_mm"]:+.2f}  y {r["err_ty_mm"]:+.2f}  '
               f'z {r["err_tz_mm"]:+.2f} mm  |  rot {r["err_rot_deg"]:.2f} deg')
        o.append(f'<g class="pt" data-tip="{html.escape(tip)}">'
                 f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="9" fill="transparent"/>'
                 f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="var(--series-1)" '
                 f'stroke="var(--panel)" stroke-width="2"/>'
                 f'<text x="{cx+9:.1f}" y="{cy-7:.1f}" font-size="10" '
                 f'fill="var(--muted)">{r["trial"]}</text></g>')
    o.append(f'<text x="{(m["l"]+W-m["r"])/2:.0f}" y="{H-8}" text-anchor="middle" '
             f'font-size="12" fill="var(--secondary)">camera-frame dx (mm)</text>')
    o.append(f'<text transform="translate(16,{(m["t"]+H-m["b"])/2:.0f}) rotate(-90)" '
             f'text-anchor="middle" font-size="12" fill="var(--secondary)">'
             f'camera-frame dy (mm)</text>')
    return "\n".join(o) + "</svg>"


def small_multiple(recs, key, unit, title, color, W=420, H=200):
    """One axis of the error, per demo, against zero. Same form for all six."""
    m = dict(l=48, r=14, t=30, b=28)
    v = np.array([r[key] for r in recs])
    lim = max(abs(v).max() * 1.3, 1e-6)
    sy = _scale(-lim, lim, H - m["b"], m["t"])
    step = (W - m["l"] - m["r"]) / len(recs)
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">']
    o.append(f'<text x="{m["l"]-38}" y="15" font-size="12.5" font-weight="600" '
             f'fill="var(--primary)">{html.escape(title)}</text>')
    o.append(f'<text x="{W-m["r"]}" y="15" text-anchor="end" font-size="11" '
             f'fill="var(--muted)">mean {v.mean():+.2f} &#177; {v.std():.2f} {unit}</text>')
    for t in _nice(-lim, lim, 4):
        zero = abs(t) < 1e-12
        o.append(f'<line x1="{m["l"]}" y1="{sy(t):.1f}" x2="{W-m["r"]}" y2="{sy(t):.1f}" '
                 f'stroke="{"var(--axis)" if zero else "var(--grid)"}" '
                 f'stroke-width="{2 if zero else 1}"/>')
        o.append(f'<text x="{m["l"]-7}" y="{sy(t)+4:.1f}" text-anchor="end" font-size="10" '
                 f'fill="var(--muted)">{t:g}</text>')
    for i, r in enumerate(recs):
        cx = m["l"] + step * (i + 0.5)
        y0, y1 = sy(0), sy(r[key])
        o.append(f'<g class="pt" data-tip="trial {r["trial"]}  {key} {r[key]:+.2f} {unit}">'
                 f'<rect x="{cx-step/2:.1f}" y="{m["t"]}" width="{step:.1f}" '
                 f'height="{H-m["b"]-m["t"]:.1f}" fill="transparent"/>'
                 f'<line x1="{cx:.1f}" y1="{y0:.1f}" x2="{cx:.1f}" y2="{y1:.1f}" '
                 f'stroke="{color}" stroke-width="2" opacity=".45"/>'
                 f'<circle cx="{cx:.1f}" cy="{y1:.1f}" r="4" fill="{color}" '
                 f'stroke="var(--panel)" stroke-width="1.5"/></g>')
    o.append(f'<text x="{m["l"]-38}" y="{H-6}" font-size="10" fill="var(--muted)">'
             f'demo {recs[0]["trial"]}</text>')
    o.append(f'<text x="{W-m["r"]}" y="{H-6}" text-anchor="end" font-size="10" '
             f'fill="var(--muted)">{recs[-1]["trial"]}</text>')
    return "\n".join(o) + "</svg>"


def per_trial_components(recs, series, W=860, H=330):
    """dx, dy, dz per demo against the zero line. Three series, one unit, one axis."""
    m = dict(l=58, r=18, t=16, b=46)
    keys = [("end_cam_dx_mm", "dx"), ("end_cam_dy_mm", "dy"), ("end_cam_dz_mm", "dz")]
    vals = [r[k] for r in recs for k, _ in keys]
    lim = max(abs(min(vals)), abs(max(vals))) * 1.18
    sy = _scale(-lim, lim, H - m["b"], m["t"])
    step = (W - m["l"] - m["r"]) / len(recs)
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Per-demo position error '
         f'components against the goal">']
    for t in _nice(-lim, lim):
        o.append(f'<line x1="{m["l"]}" y1="{sy(t):.1f}" x2="{W-m["r"]}" y2="{sy(t):.1f}" '
                 f'stroke="{"var(--axis)" if abs(t)<1e-9 else "var(--grid)"}" '
                 f'stroke-width="{2 if abs(t)<1e-9 else 1}"/>')
        o.append(f'<text x="{m["l"]-9}" y="{sy(t)+4:.1f}" text-anchor="end" font-size="11" '
                 f'fill="var(--muted)">{t:g}</text>')
    for i, r in enumerate(recs):
        cx = m["l"] + step * (i + 0.5)
        o.append(f'<text x="{cx:.1f}" y="{H-m["b"]+18}" text-anchor="middle" font-size="10" '
                 f'fill="var(--muted)">{r["trial"]}</text>')
        for j, (k, lab) in enumerate(keys):
            x = cx + (j - 1) * min(9, step / 3.4)
            tip = f'trial {r["trial"]}  {lab} {r[k]:+.2f} mm'
            o.append(f'<g class="pt" data-tip="{html.escape(tip)}">'
                     f'<circle cx="{x:.1f}" cy="{sy(r[k]):.1f}" r="8" fill="transparent"/>'
                     f'<circle cx="{x:.1f}" cy="{sy(r[k]):.1f}" r="4.2" '
                     f'fill="var(--series-{j+1})" stroke="var(--panel)" stroke-width="2"/></g>')
    o.append(f'<text x="{(m["l"]+W-m["r"])/2:.0f}" y="{H-8}" text-anchor="middle" '
             f'font-size="12" fill="var(--secondary)">demo</text>')
    o.append(f'<text transform="translate(14,{(m["t"]+H-m["b"])/2:.0f}) rotate(-90)" '
             f'text-anchor="middle" font-size="12" fill="var(--secondary)">error (mm)</text>')
    return "\n".join(o) + "</svg>"


def per_trial_bars(recs, key, unit, W=860, H=260, label=""):
    """One series: a value per demo, bars from the baseline."""
    m = dict(l=58, r=18, t=16, b=46)
    vals = [r[key] for r in recs]
    hi = max(vals) * 1.18
    sy = _scale(0, hi, H - m["b"], m["t"])
    step = (W - m["l"] - m["r"]) / len(recs)
    bw = min(26, step - 4)
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(label)}">']
    for t in _nice(0, hi):
        o.append(f'<line x1="{m["l"]}" y1="{sy(t):.1f}" x2="{W-m["r"]}" y2="{sy(t):.1f}" '
                 f'stroke="var(--grid)" stroke-width="1"/>')
        o.append(f'<text x="{m["l"]-9}" y="{sy(t)+4:.1f}" text-anchor="end" font-size="11" '
                 f'fill="var(--muted)">{t:g}</text>')
    mean = float(np.mean(vals))
    o.append(f'<line x1="{m["l"]}" y1="{sy(mean):.1f}" x2="{W-m["r"]}" y2="{sy(mean):.1f}" '
             f'stroke="var(--secondary)" stroke-width="2" stroke-dasharray="5 4"/>')
    o.append(f'<text x="{W-m["r"]}" y="{sy(mean)-7:.1f}" text-anchor="end" font-size="11" '
             f'fill="var(--secondary)">mean {mean:.2f} {unit}</text>')
    for i, r in enumerate(recs):
        cx = m["l"] + step * (i + 0.5)
        y, h = sy(r[key]), sy(0) - sy(r[key])
        tip = f'trial {r["trial"]}  {r[key]:.2f} {unit}'
        o.append(f'<g class="pt" data-tip="{html.escape(tip)}">'
                 f'<rect x="{cx-bw/2:.1f}" y="{m["t"]}" width="{bw:.1f}" '
                 f'height="{H-m["b"]-m["t"]:.1f}" fill="transparent"/>'
                 f'<rect x="{cx-bw/2:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{max(h,1):.1f}" '
                 f'rx="4" fill="var(--series-1)"/></g>')
        o.append(f'<text x="{cx:.1f}" y="{H-m["b"]+18}" text-anchor="middle" font-size="10" '
                 f'fill="var(--muted)">{r["trial"]}</text>')
    o.append(f'<line x1="{m["l"]}" y1="{sy(0):.1f}" x2="{W-m["r"]}" y2="{sy(0):.1f}" '
             f'stroke="var(--axis)" stroke-width="2"/>')
    o.append(f'<text transform="translate(14,{(m["t"]+H-m["b"])/2:.0f}) rotate(-90)" '
             f'text-anchor="middle" font-size="12" fill="var(--secondary)">{unit}</text>')
    return "\n".join(o) + "</svg>"


def convergence(recs, series, W=860, H=330):
    """Start error -> end error per demo, on a log axis: four decades in one view."""
    m = dict(l=70, r=100, t=16, b=46)
    s0 = [r["start_pos_mm"] for r in recs]
    s1 = [r["err_pos_mm"] for r in recs]
    lo, hi = 10 ** np.floor(np.log10(min(s1) * 0.7)), 10 ** np.ceil(np.log10(max(s0) * 1.2))
    sx = _scale(np.log10(lo), np.log10(hi), m["l"], W - m["r"])
    step = (H - m["t"] - m["b"]) / len(recs)
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Start to end error per demo">']
    d = int(np.log10(lo))
    while 10 ** d <= hi * 1.001:
        x = sx(d)
        o.append(f'<line x1="{x:.1f}" y1="{m["t"]}" x2="{x:.1f}" y2="{H-m["b"]}" '
                 f'stroke="var(--grid)" stroke-width="1"/>')
        o.append(f'<text x="{x:.1f}" y="{H-m["b"]+18}" text-anchor="middle" font-size="11" '
                 f'fill="var(--muted)">{10**d:g}</text>')
        d += 1
    for i, r in enumerate(recs):
        y = m["t"] + step * (i + 0.5)
        a, b = sx(np.log10(s0[i])), sx(np.log10(s1[i]))
        tip = f'trial {r["trial"]}  {s0[i]:.0f} mm -> {s1[i]:.2f} mm'
        o.append(f'<g class="pt" data-tip="{html.escape(tip)}">'
                 f'<rect x="{m["l"]}" y="{y-step/2:.1f}" width="{W-m["l"]-m["r"]:.1f}" '
                 f'height="{step:.1f}" fill="transparent"/>'
                 f'<line x1="{a:.1f}" y1="{y:.1f}" x2="{b:.1f}" y2="{y:.1f}" '
                 f'stroke="var(--axis)" stroke-width="2"/>'
                 f'<circle cx="{a:.1f}" cy="{y:.1f}" r="4.5" fill="var(--series-2)" '
                 f'stroke="var(--panel)" stroke-width="2"/>'
                 f'<circle cx="{b:.1f}" cy="{y:.1f}" r="4.5" fill="var(--series-1)" '
                 f'stroke="var(--panel)" stroke-width="2"/></g>')
        o.append(f'<text x="{m["l"]-9}" y="{y+4:.1f}" text-anchor="end" font-size="10" '
                 f'fill="var(--muted)">{r["trial"]}</text>')
        o.append(f'<text x="{W-m["r"]+8}" y="{y+4:.1f}" font-size="10" '
                 f'fill="var(--muted)">{s1[i]:.2f} mm</text>')
    o.append(f'<text x="{(m["l"]+W-m["r"])/2:.0f}" y="{H-8}" text-anchor="middle" '
             f'font-size="12" fill="var(--secondary)">'
             f'position error vs the goal (mm, log scale)</text>')
    return "\n".join(o) + "</svg>"


def scatter3d(recs, color, W=860, H=520):
    """
    Orbitable 3D scatter of the final error about the goal. Hand-rolled projection
    so the page stays self-contained -- no CDN, works from file:// and offline.

    It draws once on load, so printing to PDF captures the default view rather
    than an empty box.
    """
    pts = [{"i": r["trial"], "p": [r["err_tx_mm"], r["err_ty_mm"], r["err_tz_mm"]],
            "rot": round(r["err_rot_deg"], 2)} for r in recs]
    lim = max(1.0, max(abs(v) for r in recs
                       for v in (r["err_tx_mm"], r["err_ty_mm"], r["err_tz_mm"])) * 1.25)
    js = """
(function(){
  var D=__DATA__, LIM=__LIM__, C="__COLOR__", W=__W__, H=__H__;
  var svg=document.getElementById('s3d'), tip=document.getElementById('tip');
  var az=-0.62, el=0.42, zoom=1, drag=null;
  var NS='http://www.w3.org/2000/svg';
  function rot(p){
    var ca=Math.cos(az),sa=Math.sin(az),ce=Math.cos(el),se=Math.sin(el);
    var x=p[0]*ca-p[1]*sa, y=p[0]*sa+p[1]*ca, z=p[2];
    return [x, y*ce-z*se, y*se+z*ce];
  }
  function px(q){ var s=(Math.min(W,H)*0.33/LIM)*zoom;
                  return [W/2+q[0]*s, H/2-q[2]*s]; }
  function P(p){ return px(rot(p)); }
  function el2(n,a){ var e=document.createElementNS(NS,n);
    for(var k in a) e.setAttribute(k,a[k]); return e; }
  function ring(axis){
    var d=[],i;
    for(i=0;i<=64;i++){ var t=i/64*2*Math.PI, c=Math.cos(t), s=Math.sin(t), v;
      v = axis===0?[0,c,s] : axis===1?[c,0,s] : [c,s,0];
      var q=P(v); d.push((i?'L':'M')+q[0].toFixed(1)+' '+q[1].toFixed(1)); }
    return d.join(' ');
  }
  function draw(){
    while(svg.firstChild) svg.removeChild(svg.firstChild);
    [0,1,2].forEach(function(a){
      svg.appendChild(el2('path',{d:ring(a),fill:'none',stroke:'var(--axis)',
        'stroke-width':1,'stroke-dasharray':'3 4',opacity:.75}));
    });
    var names=['x','y','z'];
    [[1,0,0],[0,1,0],[0,0,1]].forEach(function(u,k){
      var a=P([-u[0]*LIM,-u[1]*LIM,-u[2]*LIM]), b=P([u[0]*LIM,u[1]*LIM,u[2]*LIM]);
      svg.appendChild(el2('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],
        stroke:'var(--grid)','stroke-width':1}));
      var t=document.createElementNS(NS,'text');
      t.setAttribute('x',b[0]+5); t.setAttribute('y',b[1]-4);
      t.setAttribute('font-size',11); t.setAttribute('fill','var(--muted)');
      t.textContent=names[k]+' '+LIM.toFixed(1)+' mm'; svg.appendChild(t);
    });
    var o=P([0,0,0]);
    svg.appendChild(el2('circle',{cx:o[0],cy:o[1],r:3.5,fill:'var(--primary)'}));
    var lab=document.createElementNS(NS,'text');
    lab.setAttribute('x',o[0]+7); lab.setAttribute('y',o[1]-7);
    lab.setAttribute('font-size',11); lab.setAttribute('font-weight',600);
    lab.setAttribute('fill','var(--secondary)'); lab.textContent='ground truth';
    svg.appendChild(lab);
    D.map(function(d){ var q=rot(d.p); return {d:d,q:q,s:px(q)}; })
     .sort(function(a,b){ return b.q[1]-a.q[1]; })
     .forEach(function(e){
       var r=4.2+1.6*(e.q[1]/LIM);
       var g=el2('g',{class:'pt'});
       g.dataset.tip='trial '+e.d.i+'   x '+e.d.p[0].toFixed(2)+'  y '+e.d.p[1].toFixed(2)
         +'  z '+e.d.p[2].toFixed(2)+' mm   |   rot '+e.d.rot+' deg';
       var drop=P([e.d.p[0],e.d.p[1],-LIM]);
       g.appendChild(el2('line',{x1:e.s[0],y1:e.s[1],x2:drop[0],y2:drop[1],
         stroke:C,'stroke-width':1,opacity:.22}));
       g.appendChild(el2('circle',{cx:e.s[0],cy:e.s[1],r:Math.max(r,2.5),fill:C,
         stroke:'var(--panel)','stroke-width':1.5}));
       var n=document.createElementNS(NS,'text');
       n.setAttribute('x',e.s[0]+7); n.setAttribute('y',e.s[1]-6);
       n.setAttribute('font-size',9.5); n.setAttribute('fill','var(--muted)');
       n.textContent=e.d.i; g.appendChild(n);
       g.addEventListener('pointerenter',function(){ tip.textContent=g.dataset.tip;
         tip.style.opacity=1; });
       g.addEventListener('pointermove',function(ev){
         tip.style.left=Math.min(ev.clientX+14,innerWidth-tip.offsetWidth-8)+'px';
         tip.style.top=(ev.clientY-34)+'px'; });
       g.addEventListener('pointerleave',function(){ tip.style.opacity=0; });
       svg.appendChild(g);
     });
  }
  svg.addEventListener('pointerdown',function(e){ drag=[e.clientX,e.clientY];
    svg.setPointerCapture(e.pointerId); });
  svg.addEventListener('pointerup',function(e){ drag=null; });
  svg.addEventListener('pointermove',function(e){
    if(!drag) return;
    az+=(e.clientX-drag[0])*0.011; el+=(e.clientY-drag[1])*0.011;
    el=Math.max(-1.45,Math.min(1.45,el)); drag=[e.clientX,e.clientY]; draw(); });
  svg.addEventListener('wheel',function(e){ e.preventDefault();
    zoom=Math.max(0.45,Math.min(3.2,zoom*(e.deltaY<0?1.12:0.89))); draw(); },
    {passive:false});
  document.getElementById('r3d').addEventListener('click',function(){
    az=-0.62; el=0.42; zoom=1; draw(); });
  draw();
})();
"""
    js = (js.replace("__DATA__", json.dumps(pts)).replace("__LIM__", f"{lim:.4f}")
            .replace("__COLOR__", color).replace("__W__", str(W)).replace("__H__", str(H)))
    return (f'<svg id="s3d" viewBox="0 0 {W} {H}" style="touch-action:none;cursor:grab" '
            f'role="img" aria-label="Interactive 3D scatter of the final error about the '
            f'goal"></svg><div class="hint"><span>drag to orbit &middot; scroll to zoom'
            f'</span><button id="r3d" type="button">reset view</button></div>'
            f'<script>{js}</script>')


def _legend(items):
    sp = "".join(
        f'<span class="lg"><i style="background:var(--series-{i+1})"></i>{html.escape(t)}</span>'
        for i, t in enumerate(items))
    return f'<div class="legend">{sp}</div>'


def _stat(v, label, sub=""):
    return (f'<div class="stat"><div class="v">{v}</div><div class="l">{html.escape(label)}</div>'
            + (f'<div class="s">{html.escape(sub)}</div>' if sub else "") + "</div>")


def render_html(hdr, recs, ok, bad, unfinished, fit, shots, goal, series):
    dp = np.array([r["err_pos_mm"] for r in recs])
    dr = np.array([r["err_rot_deg"] for r in recs])
    tcp = np.array([np.linalg.norm([r["err_tcp_tx_mm"], r["err_tcp_ty_mm"],
                                    r["err_tcp_tz_mm"]]) for r in recs])
    lever = float(np.linalg.norm(goal[:3, 3]) * 1000)
    c1, c2 = series[0][0], series[1][0]
    _css_vars_light = "\n        ".join(
        [f"--{k}: {v[0]};" for k, v in INK.items()]
        + [f"--series-{i+1}: {c[0]};" for i, c in enumerate(series)])

    def panels(prefix, c_t, c_r):
        return "".join(
            f'<div class="card sm">{small_multiple(recs, k, u, t, c)}</div>'
            for k, u, t, c in [
                (f"{prefix}tx_mm", "mm", "x error", c_t),
                (f"{prefix}ty_mm", "mm", "y error", c_t),
                (f"{prefix}tz_mm", "mm", "z error", c_t),
                (f"{prefix}rx_deg", "deg", "rotation about x", c_r),
                (f"{prefix}ry_deg", "deg", "rotation about y", c_r),
                (f"{prefix}rz_deg", "deg", "rotation about z", c_r)])

    axes = panels("err_", c1, c2)
    axes_tcp = panels("err_tcp_", c1, c2)
    n_done = len(ok) + len(bad)
    cols = list(recs[0].keys())
    table = ("<table><thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols)
             + "</tr></thead><tbody>"
             + "".join("<tr>" + "".join(
                 f"<td>{(f'{v:.3f}' if isinstance(v, float) else html.escape(str(v)))}</td>"
                 for v in r.values()) + "</tr>" for r in recs)
             + "</tbody></table>")
    gallery = "".join(
        f'<figure><img src="data:image/png;base64,{shots[t]}" alt="Demo {t} VS start pose"/>'
        f'<figcaption>demo {t} &middot; start '
        f'{recs[i]["start_pos_mm"]:.0f} mm, {recs[i]["start_rot_deg"]:.0f}&deg; &rarr; final '
        f'{recs[i]["err_pos_mm"]:.2f} mm, {recs[i]["err_rot_deg"]:.2f}&deg;'
        f'</figcaption></figure>'
        for i, t in enumerate(ok) if t in shots)

    faithful = fit["pos_max_mm"] < 2.0
    note = (f'The log stores the seven arm joints but not the waist, so the waist was '
            f'recovered by fitting all {len(ok)+len(bad)+len(unfinished)} trials at once: '
            f'{np.round(fit["waist_deg"],2).tolist()} deg. That drops the FK residual from '
            f'{fit["pos_rms_before_mm"]:.1f} mm to {fit["pos_rms_mm"]:.2f} mm RMS '
            f'(worst {fit["pos_max_mm"]:.2f} mm), so the renders below show the real '
            f'start poses.' if faithful else
            f'WARNING: the waist fit left {fit["pos_max_mm"]:.1f} mm of residual, so the '
            f'rendered start poses are approximate.')

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Visual Servoing Trials</title>
<style>
    {_css(series)}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; background:var(--surface); color:var(--primary);
      font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }}
    .wrap {{ max-width:960px; margin:0 auto; padding:40px 16px 72px; }}
    h1 {{ font-size:26px; margin:0 0 6px; letter-spacing:-.01em; }}
    h2 {{ font-size:17px; margin:40px 0 4px; letter-spacing:-.01em; }}
    p.sub {{ color:var(--secondary); margin:0 0 4px; }}
    p.cap {{ color:var(--muted); font-size:13px; margin:2px 0 14px; }}
    .stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
      gap:12px; margin:24px 0 8px; }}
    .stat {{ background:var(--panel); border:1px solid var(--grid); border-radius:12px;
      padding:16px 18px; }}
    .stat .v {{ font-size:27px; font-weight:650; letter-spacing:-.02em; }}
    .stat .l {{ color:var(--secondary); font-size:13px; margin-top:2px; }}
    .stat .s {{ color:var(--muted); font-size:12px; margin-top:3px; }}
    .card {{ background:var(--panel); border:1px solid var(--grid); border-radius:14px;
      padding:14px 14px 6px; }}
    svg {{ width:100%; height:auto; display:block; }}
    .legend {{ display:flex; gap:18px; flex-wrap:wrap; margin:2px 0 10px; }}
    .lg {{ display:inline-flex; align-items:center; gap:7px; font-size:13px;
      color:var(--secondary); }}
    .lg i {{ width:11px; height:11px; border-radius:3px; display:inline-block; }}
    .grid6 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(290px,1fr));
      gap:12px; }}
    .card.sm {{ padding:10px 10px 2px; }}
    .gal {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(290px,1fr)); gap:14px; }}
    figure {{ margin:0; background:var(--panel); border:1px solid var(--grid);
      border-radius:12px; overflow:hidden; }}
    figure img {{ width:100%; display:block; background:#fff; }}
    figcaption {{ font-size:12px; color:var(--secondary); padding:9px 11px; }}
    details {{ margin-top:14px; }} summary {{ cursor:pointer; color:var(--secondary);
      font-size:14px; }}
    table {{ border-collapse:collapse; width:100%; font-size:11.5px; margin-top:12px;
      display:block; overflow-x:auto; }}
    th,td {{ border-bottom:1px solid var(--grid); padding:5px 8px; text-align:right;
      white-space:nowrap; }}
    th {{ color:var(--secondary); font-weight:600; text-align:right; position:sticky; top:0;
      background:var(--panel); }}
    #tip {{ position:fixed; pointer-events:none; opacity:0; transition:opacity .1s;
      background:var(--primary); color:var(--surface); font-size:12px; padding:6px 9px;
      border-radius:7px; z-index:9; white-space:nowrap; }}
    .pt {{ cursor:crosshair; }}
    .note {{ background:var(--panel); border:1px solid var(--grid); border-left:3px solid
      var(--series-1); border-radius:9px; padding:12px 14px; color:var(--secondary);
      font-size:13.5px; margin:16px 0; }}
    .only-print {{ display:none; }}
    .axes2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(330px,1fr));
      gap:12px; font-size:13px; color:var(--secondary); }}
    table.ax {{ display:table; width:auto; margin:8px 0 6px; font-size:12.5px; }}
    table.ax td {{ border:0; padding:2px 10px 2px 0; text-align:left; white-space:nowrap; }}
    table.ax td:first-child {{ color:var(--series-1); font-weight:650; }}
    table.ax td:last-child {{ color:var(--muted); font-variant-numeric:tabular-nums; }}
    .hint {{ display:flex; align-items:center; gap:14px; flex-wrap:wrap;
      padding:2px 4px 10px; color:var(--muted); font-size:12px; }}
    .hint button {{ margin-left:auto; font:inherit; color:var(--secondary);
      background:transparent; border:1px solid var(--grid); border-radius:7px;
      padding:4px 10px; cursor:pointer; }}
    .hint button:hover {{ border-color:var(--axis); }}
    .tgl {{ display:inline-flex; align-items:center; gap:6px; cursor:pointer;
      color:var(--secondary); }}
    #s3d {{ cursor:grab; }} #s3d:active {{ cursor:grabbing; }}

    /* Paper. Force the light tokens whatever the screen is set to -- a dark
       background is not something to print -- keep the series hues exact, and
       never split a chart or a figure across a page. */
    @page {{ size: A4; margin: 14mm 12mm; }}
    @media print {{
      :root, :root[data-theme="dark"] {{
        color-scheme: light;
        {_css_vars_light}
      }}
      body {{ background:#fff; }}
      .wrap {{ max-width:none; padding:0; }}
      * {{ -webkit-print-color-adjust:exact; print-color-adjust:exact; }}
      h1 {{ font-size:21px; }} h2 {{ font-size:15px; margin:18px 0 4px; break-after:avoid; }}
      p.sub, p.cap {{ font-size:11.5px; }}
      .card, figure, .stat, .note, .grid6 > * {{ break-inside:avoid; }}
      .stats {{ gap:8px; }} .stat .v {{ font-size:21px; }}
      .gal {{ grid-template-columns:repeat(2,1fr); gap:9px; }}
      figure img {{ border-bottom:1px solid var(--grid); }}
      details, #tip {{ display:none !important; }}
      .only-print {{ display:block; }}
      .page-break {{ break-before:page; }}
    }}
</style></head><body><div class="wrap">

<h1>Visual servoing to pre-grasp &mdash; {len(ok)} successful demos</h1>
<p class="sub">Session {html.escape(hdr["time"])} &middot; standoff
{hdr["standoff_m"]*1000:.0f} mm, lateral trim {hdr["lateral_m"]*1000:+.1f} mm,
vertical trim {hdr["vertical_m"]*1000:+.1f} mm</p>
<p class="cap">Ground truth is the taught pre-grasp goal. The error is the SE(3)
transform between the final cube pose and the goal, read in the camera frame &mdash;
the same quantity the convergence test uses, so these numbers are the ones that
appeared on screen.</p>

<div class="stats">
  {_stat(f"{len(ok)}/{n_done}", "converged", f"{100*len(ok)/n_done:.0f}% success")}
  {_stat(f"{dp.max():.2f} mm", "worst position error", f"threshold was 1.00 mm")}
  {_stat(f"{dr.max():.2f}°", "worst rotation error", f"mean {dr.mean():.2f}°")}
  {_stat(f"{tcp.max():.2f} mm", "worst error AT THE JAWS",
         f"{lever:.0f} mm from the camera")}
</div>

<div class="note">A pose error is one rigid-body transform, but its translation
depends where on the body you read it. The loop closes on the <b>camera</b>, and
every demo finished inside the 1.00 mm threshold there. Read at the <b>TCP</b>,
74 mm away, the residual rotation adds roughly 74&nbsp;mm&nbsp;&times;&nbsp;&theta;,
so the jaws were up to {tcp.max():.2f} mm off. That larger number is the one that
matters for actually closing on the cube.</div>

<h2>What the axes mean</h2>
<p class="cap">Measured from the 19 demos at their final pose, expressed in the pelvis
frame (+x forward, +y left, +z up). The camera is bolted to the wrist, so its axes are
fixed to the hand, not to the room &mdash; these are their directions at the pre-grasp.</p>
<div class="axes2">
<div class="card sm"><b>Camera frame</b> &mdash; OpenCV optical convention. The goal is
defined here and the servo loop closes here.
<table class="ax"><tr><td>+x</td><td>image right</td><td>&nbsp;(0.07, &minus;1.00, &minus;0.02)</td></tr>
<tr><td>+y</td><td>image down &mdash; 82% down, 57% back</td><td>&nbsp;(&minus;0.57, &minus;0.03, &minus;0.82)</td></tr>
<tr><td>+z</td><td>optical axis &mdash; 82% forward, 57% down</td><td>&nbsp;(0.82, 0.07, &minus;0.57)</td></tr></table>
The optical axis points 35&deg; below horizontal, down onto the table.</div>
<div class="card sm"><b>TCP frame</b> &mdash; at the jaws, where the grasp happens.
<table class="ax"><tr><td>+x</td><td>gripper approach, straight ahead</td><td>&nbsp;(0.99, 0.08, &minus;0.09)</td></tr>
<tr><td>+y</td><td>jaw opening axis, to the left</td><td>&nbsp;(&minus;0.08, 1.00, &minus;0.04)</td></tr>
<tr><td>+z</td><td>vertical, up</td><td>&nbsp;(0.08, 0.05, 1.00)</td></tr></table>
Rotation errors are about these same axes, right-handed.</div>
</div>

<h2>Each error on its own axis &mdash; camera frame</h2>
<p class="cap">This is where the loop closes, so these are the numbers the 1.00 mm
convergence test saw. Zero is ground truth; each stick is one demo.</p>
<div class="grid6">{axes}</div>

<h2 class="page-break">Each error on its own axis &mdash; at the gripper (TCP)</h2>
<p class="cap">The same six errors read {lever:.0f} mm away at the jaws, where the grasp
actually happens. Translation picks up roughly {lever:.0f}&nbsp;mm&nbsp;&times;&nbsp;&theta;
from the residual rotation, so these run larger; the rotations are identical in
magnitude, only re-expressed about the TCP axes.</p>
<div class="grid6">{axes_tcp}</div>

<h2 class="page-break">Where each demo finished, relative to ground truth</h2>
<p class="cap">All three position axes at once &mdash; drag to orbit, scroll to zoom.
The goal is the origin and the dashed rings are the 1&nbsp;mm sphere. The faint
vertical line drops each point to the floor so depth reads. Rotation errors are in
the panels above.</p>
<div class="card">{scatter3d(recs, series[0][0])}</div>

<h2 class="page-break">Start poses</h2>
<div class="note">{html.escape(note)}</div>
<div class="gal">{gallery}</div>

<details><summary>Data table ({len(recs)} rows &mdash; same contents as
successful_demos.csv)</summary>{table}</details>
<p class="cap only-print">Per-demo figures for all {len(recs)} demos and all
{len(cols)} columns are in <b>successful_demos.csv</b> beside this report.</p>
{"<p class='cap'>Excluded: trial " + ", ".join(str(t) for t in bad) + " did not converge."
 if bad else ""}
{"<p class='cap'>Trial " + ", ".join(str(t) for t in unfinished) +
 " was marked but never run.</p>" if unfinished else ""}

</div><div id="tip"></div><script>
const tip=document.getElementById('tip');
document.querySelectorAll('.pt').forEach(el=>{{
  el.addEventListener('pointerenter',e=>{{tip.textContent=el.dataset.tip;tip.style.opacity=1;}});
  el.addEventListener('pointermove',e=>{{
    tip.style.left=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8)+'px';
    tip.style.top=(e.clientY-34)+'px';}});
  el.addEventListener('pointerleave',()=>tip.style.opacity=0);
}});
</script></body></html>"""
