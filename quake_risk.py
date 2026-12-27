"""Exploratory earthquake risk scoring (not prediction): model score for M5.5+ activity per 2x2 degree cell.

pip install pandas numpy scipy scikit-learn
python quake_risk.py      # then open globe.html
"""
import io, json, time, datetime as dt, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

START = 1990
THIS_YEAR = dt.date.today().year
NLAT, NLON, NCELL = 90, 180, 16200


def download():
    cache = Path("quakes.csv")
    if cache.exists():                       # delete it to refresh
        return pd.read_csv(cache)
    parts = []
    for y in range(START, THIS_YEAR + 1):    # one year per request, well under the 20,000 limit
        url = ("https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv"
               f"&starttime={y}-01-01&endtime={y+1}-01-01&minmagnitude=5.5&eventtype=earthquake")
        with urllib.request.urlopen(url, timeout=120) as r:
            parts.append(pd.read_csv(io.BytesIO(r.read())))
        print(y, len(parts[-1]))
        time.sleep(1)
    df = pd.concat(parts).drop_duplicates("id")
    df.to_csv(cache, index=False)
    return df


def unit_xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]


def smoother(xyz, sigma_km):
    """Gaussian neighbour average using true distance on the sphere."""
    s = sigma_km / 6371
    tree = cKDTree(xyz)
    d = tree.sparse_distance_matrix(tree, 3 * s, output_type="ndarray")
    W = sparse.csr_matrix((np.exp(-0.5 * (d["v"] / s) ** 2), (d["i"], d["j"])), (NCELL, NCELL))
    return sparse.diags(1 / np.asarray(W.sum(1)).ravel()) @ W


def features(counts, y, smooth):
    """Features for year index y. Only counts[:y] (earlier years) are used."""
    past = counts[:y]
    base = [past.mean(0), past[-1], past[-5:].mean(0)]
    return np.column_stack(base + [W @ b for W in smooth for b in base])


def top_hits(score, hit, area, by_area=False):
    """Share of hit cells inside the riskiest 5%. Ties are broken randomly."""
    order = np.lexsort((np.random.default_rng(0).random(NCELL), -score))
    if by_area:
        k = np.searchsorted(np.cumsum(area[order]), 0.05 * area.sum())
    else:
        k = int(0.05 * NCELL)
    return hit[order[:k]].sum() / hit.sum()


def main():
    df = download()
    df["year"] = pd.to_datetime(df["time"], utc=True, format="ISO8601").dt.year
    df = df[df.year.between(START, THIS_YEAR)]
    i = np.clip(((df.latitude + 90) // 2).astype(int), 0, NLAT - 1)
    j = ((df.longitude + 180) // 2).astype(int) % NLON
    counts = np.zeros((THIS_YEAR - START + 1, NCELL))
    np.add.at(counts, (df.year.values - START, (i * NLON + j).values), 1)

    lat = np.repeat(np.arange(-89, 90, 2), NLON)
    lon = np.tile(np.arange(-179, 180, 2), NLAT)
    xyz = unit_xyz(lat, lon)
    area = np.cos(np.radians(lat))
    smooth = [smoother(xyz, 250), smoother(xyz, 700)]

    X = {y: features(counts, y - START, smooth) for y in range(2000, THIS_YEAR + 2)}
    label = lambda y: counts[y - START] > 0

    def fit(years):
        m = HistGradientBoostingClassifier(max_iter=90, learning_rate=0.05,
                                           max_leaf_nodes=15, min_samples_leaf=200,
                                           early_stopping=False, random_state=0)
        return m.fit(np.vstack([X[y] for y in years]), np.concatenate([label(y) for y in years]))

    model = fit(range(2000, 2015))
    test = [y for y in range(2018, 2026) if y < THIS_YEAR]
    scores = {
        "model": lambda y: model.predict_proba(X[y])[:, 1],
        "baseline: past average": lambda y: X[y][:, 0],
        "baseline: smoothed 250 km": lambda y: X[y][:, 3],
    }
    print(f"\nTest years {test[0]}-{test[-1]}")
    print(f"{'':28}{'ROC AUC':>8}{'top 5% cells':>14}{'top 5% area':>13}")
    truth = np.concatenate([label(y) for y in test])
    for name, f in scores.items():
        p = [f(y) for y in test]
        auc = roc_auc_score(truth, np.concatenate(p))
        cells = np.mean([top_hits(s, label(y), area) for s, y in zip(p, test)])
        by_area = np.mean([top_hits(s, label(y), area, True) for s, y in zip(p, test)])
        print(f"{name:28}{auc:8.3f}{cells:14.1%}{by_area:13.1%}")

    # Score the next calendar year, retrained on all available complete historical years
    final = fit(range(2000, THIS_YEAR))
    target = THIS_YEAR + 1
    risk = final.predict_proba(X[target])[:, 1]
    top = pd.DataFrame({"lat": lat, "lon": lon, "risk": risk}).sort_values("risk", ascending=False)
    top.to_csv(f"risk_{target}.csv", index=False)

    # name each cell after the region most often mentioned by its past quakes
    region = df.place.fillna("").str.split(", ").str[-1] if "place" in df else pd.Series("", index=df.index)
    names = region.groupby(i * NLON + j).agg(lambda v: v.mode().iat[0])
    areas, seen = [], set()
    for k, row in top.iterrows():
        name = names.get(k, "") or f"{row.lat}, {row.lon}"
        if name not in seen:
            seen.add(name)
            areas.append([name, int(row.lat), int(row.lon), round(float(row.risk), 3)])
        if len(areas) == 10:
            break
    quakes = df[["year", "latitude", "longitude", "mag"]].round(2).values.tolist()
    data = json.dumps({"target": target, "risk": np.round(risk, 3).tolist(), "areas": areas, "quakes": quakes})
    Path("globe.html").write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    print(f"\nWrote globe.html and risk_{target}.csv")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#07111f">
<title>QuakeScope | Global Earthquake Risk Explorer</title>
<style>
:root{color-scheme:dark;--bg:#07111f;--panel:#0d1b2b;--panel2:#102238;--line:#20364d;--text:#e8f1fb;--muted:#91a6bc;--cyan:#42d6d0;--red:#ff5d67;--amber:#ffbd59}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif}
.app{min-height:100vh;display:grid;grid-template-columns:370px minmax(0,1fr)}
aside{height:100vh;overflow:auto;padding:24px;background:linear-gradient(180deg,#0d1b2b,#091625);border-right:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:12px;margin-bottom:24px}.logo{width:38px;height:38px;border-radius:12px;background:linear-gradient(135deg,#38d9d2,#178dba);display:grid;place-items:center;color:#061321;font-size:20px;font-weight:900}
.brand h1{font-size:18px;letter-spacing:.02em;margin:0}.brand p{margin:2px 0 0;color:var(--muted);font-size:11px;letter-spacing:.12em;text-transform:uppercase}
.eyebrow{color:var(--cyan);font-size:10px;font-weight:800;letter-spacing:.16em;text-transform:uppercase}
.intro{padding:16px;border:1px solid var(--line);border-radius:16px;background:linear-gradient(145deg,#10263a,#0d1b2b);margin-bottom:18px}
.intro h2{font-size:17px;line-height:1.25;margin:7px 0}.intro p{color:var(--muted);font-size:12px;margin:8px 0 0}
.section{margin:20px 0}.section-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}.section h3{font-size:12px;text-transform:uppercase;letter-spacing:.1em;color:#c6d6e7;margin:0}
.pill{font-size:10px;color:var(--cyan);background:#12333e;border:1px solid #1c5960;padding:3px 8px;border-radius:99px}
.legend{display:grid;gap:8px}.legend-row{display:flex;align-items:center;gap:9px;color:var(--muted);font-size:12px}.swatch{width:10px;height:10px;border-radius:3px}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:9px}.stat{padding:12px;border:1px solid var(--line);border-radius:12px;background:#0d2032}.stat b{display:block;font-size:20px;letter-spacing:-.04em}.stat span{color:var(--muted);font-size:10px;text-transform:uppercase;letter-spacing:.08em}
select,input,button{font:inherit}select,input{width:100%;background:#0a1725;color:var(--text);border:1px solid #29435c;border-radius:9px;padding:9px 10px;outline:none}select:focus,input:focus{border-color:var(--cyan)}
.controls{display:grid;gap:8px}.toggle{display:flex;align-items:center;gap:9px;color:var(--muted);font-size:12px}.toggle input{width:auto;accent-color:var(--cyan)}
.places{list-style:none;padding:0;margin:0;display:grid;gap:7px;counter-reset:place}.places li{counter-increment:place}.place-btn{width:100%;display:flex;align-items:center;gap:10px;text-align:left;padding:9px;border:1px solid transparent;border-radius:10px;background:#102238;color:var(--text);cursor:pointer}.place-btn:hover{border-color:#39718a;background:#142c42}.rank{width:22px;height:22px;display:grid;place-items:center;border-radius:7px;background:#1c3a50;color:var(--cyan);font-size:11px;font-weight:800;flex:none}.place-name{min-width:0;flex:1}.place-name b{display:block;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.place-name small{color:var(--muted);font-size:10px}.score{font-weight:800;color:var(--amber);font-size:12px}
.note{padding:11px;border-radius:10px;background:#2a2419;border:1px solid #5a4828;color:#e8d5ae;font-size:11px}
main{min-width:0;position:relative;display:flex;flex-direction:column;min-height:100vh}.topbar{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:16px 22px;border-bottom:1px solid var(--line);background:#091625}.topbar strong{font-size:13px}.topbar span{color:var(--muted);font-size:11px}.live-dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--cyan);margin-right:7px;box-shadow:0 0 10px var(--cyan)}
.map-wrap{position:relative;flex:1;min-height:500px;background:radial-gradient(ellipse at center,#132c42 0,#081523 65%)}#globe{position:absolute;inset:0}
.map-hint{position:absolute;left:18px;bottom:16px;padding:8px 11px;border:1px solid #29435c;border-radius:9px;background:#07111fd9;color:var(--muted);font-size:11px;pointer-events:none}
.map-tools{position:absolute;right:18px;top:16px;display:flex;gap:7px}.map-tools button{background:#0b1b2b;color:var(--text);border:1px solid #29435c;border-radius:9px;padding:8px 11px;cursor:pointer}.map-tools button:hover{border-color:var(--cyan)}
.detail{position:absolute;right:18px;bottom:16px;width:min(300px,calc(100% - 36px));padding:14px;border:1px solid #31506b;border-radius:14px;background:#091827ed;backdrop-filter:blur(12px);box-shadow:0 12px 35px #0006}.detail h3{margin:0 0 5px;font-size:14px}.detail p{margin:0;color:var(--muted);font-size:11px}.detail .big{font-size:25px;color:var(--amber);font-weight:800;margin:6px 0}
footer{padding:10px 20px;color:#71879e;border-top:1px solid var(--line);font-size:10px;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}
@media(max-width:850px){.app{grid-template-columns:1fr}aside{height:auto;max-height:none;border-right:0;border-bottom:1px solid var(--line)}main{min-height:75vh}.map-wrap{min-height:560px}.stats{grid-template-columns:repeat(4,1fr)}}
@media(max-width:520px){aside{padding:16px}.stats{grid-template-columns:1fr 1fr}.topbar{padding:12px 15px}.map-wrap{min-height:500px}}
</style>
</head>
<body>
<div class="app">
<aside>
 <div class="brand"><div class="logo">Q</div><div><h1>QuakeScope</h1><p>Global seismic intelligence</p></div></div>
 <div class="intro"><div class="eyebrow">Annual risk explorer · <span id="targetYear"></span></div><h2>Explore where significant earthquakes have been more frequent.</h2><p>Interactive global view of historical M5.5+ activity and a machine-learning risk score for each 2° × 2° grid cell.</p></div>
 <div class="section"><div class="section-head"><h3>At a glance</h3><span class="pill">MODEL OUTPUT</span></div><div class="stats">
  <div class="stat"><b id="cells">16,200</b><span>Grid cells</span></div>
  <div class="stat"><b id="events">—</b><span>Historical events</span></div>
  <div class="stat"><b id="highCount">810</b><span>Top 5% cells</span></div>
  <div class="stat"><b id="maxScore">—</b><span>Highest score</span></div>
 </div></div>
 <div class="section"><div class="section-head"><h3>Risk score legend</h3></div><div class="legend">
  <div class="legend-row"><i class="swatch" style="background:#ff5d67"></i>Very high · top 1% of cells</div>
  <div class="legend-row"><i class="swatch" style="background:#ffbd59"></i>High · next 4% of cells</div>
  <div class="legend-row"><i class="swatch" style="background:#29445a"></i>Lower relative score</div>
 </div></div>
 <div class="section"><div class="section-head"><h3>Map controls</h3></div><div class="controls">
  <label class="toggle"><input id="riskToggle" type="checkbox" checked> Show risk layer</label>
  <label class="toggle"><input id="quakeToggle" type="checkbox"> Show historical earthquakes</label>
  <label for="year">Historical event year</label><select id="year" disabled><option value="">Choose a year</option></select>
  <label for="search">Find a top-risk region</label><input id="search" type="search" placeholder="Search region name…">
 </div></div>
 <div class="section"><div class="section-head"><h3>Highest-scoring regions</h3><span class="pill">TOP 10</span></div><ol class="places" id="list"></ol></div>
 <div class="section note"><b>Important:</b> This is an exploratory model score, not a calibrated probability or an earthquake prediction. It cannot tell when or exactly where an earthquake will occur. Do not use it for emergency decisions.</div>
</aside>
<main>
 <div class="topbar"><div><strong>WORLD RISK MAP</strong><br><span>Click any location to inspect its grid cell</span></div><div><span class="live-dot"></span><span id="status">Model data loaded</span></div></div>
 <div class="map-wrap"><div id="globe"></div>
  <div class="map-tools"><button id="reset">Reset view</button><button id="autoRotate">Pause rotation</button></div>
  <div class="map-hint">Drag to rotate · Scroll to zoom · Click to inspect</div>
  <div class="detail" id="detail"><h3>Selected grid cell</h3><p>Choose a point on the globe to inspect its model score.</p></div>
 </div>
 <footer><span>Data: USGS earthquake catalogue · M5.5+ · 2° × 2° cells</span><span>Research / education only · Not an operational warning system</span></footer>
</main>
</div>
<script src="https://cdn.jsdelivr.net/npm/globe.gl@2.32.0/dist/globe.gl.min.js"></script>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const sorted = [...D.risk].sort((a,b)=>b-a);
const veryHigh = sorted[161], high = sorted[809];
const colour = r => r >= veryHigh ? "#ff5d67" : r >= high ? "#ffbd59" : "#29445a";
$("targetYear").textContent = D.target;
$("events").textContent = D.quakes.length.toLocaleString();
$("maxScore").textContent = (Math.max(...D.risk)*100).toFixed(1);
$("highCount").textContent = "810";
const canvas = document.createElement("canvas"); canvas.width=1440; canvas.height=720;
const ctx=canvas.getContext("2d");
D.risk.forEach((r,k)=>{ctx.fillStyle=colour(r);ctx.fillRect((k%180)*8,(89-Math.floor(k/180))*8,8,8)});
const box=$("globe");
let rotation=true;
const world=Globe()(box).width(box.clientWidth).height(box.clientHeight)
 .backgroundColor("rgba(0,0,0,0)").globeImageUrl(canvas.toDataURL()).showAtmosphere(true)
 .atmosphereColor("#2e91b5").atmosphereAltitude(.12)
 .pointLat(q=>q[1]).pointLng(q=>q[2]).pointColor(()=>"#f2f7fb")
 .pointAltitude(.008).pointRadius(q=>Math.max(.12,Math.min(.65,(q[3]-5.4)*.18)))
 .pointLabel(q=>`<div style="padding:5px"><b>M${q[3]}</b><br>${q[0]}</div>`)
 .onGlobeClick(check);
world.pointOfView({lat:10,lng:120,altitude:2.1});
world.controls().autoRotate=true;world.controls().autoRotateSpeed=.28;
function inspect(lat,lng){
 const i=Math.min(89,Math.max(0,Math.floor((lat+90)/2)));
 const j=(Math.floor((lng+180)/2)+180)%180;
 const r=D.risk[i*180+j], level=r>=veryHigh?"Very high":r>=high?"High":"Lower";
 $("detail").innerHTML=`<div class="eyebrow">${level} relative score</div><h3>Grid cell · ${lat.toFixed(1)}°, ${lng.toFixed(1)}°</h3><div class="big">${(r*100).toFixed(1)} / 100</div><p>Model score for this 2° × 2° cell. This is not a calibrated probability of an earthquake.</p>`;
}
function check(p){inspect(p.lat,p.lng)}
function renderPlaces(filter=""){
 const list=$("list");list.innerHTML="";
 D.areas.filter(a=>a[0].toLowerCase().includes(filter.toLowerCase())).forEach((a,n)=>{
  const li=document.createElement("li"),b=document.createElement("button");b.className="place-btn";
  const rank=document.createElement("span");rank.className="rank";rank.textContent=String(n+1).padStart(2,"0");
  const name=document.createElement("span");name.className="place-name";
  const title=document.createElement("b");title.textContent=a[0];
  const sub=document.createElement("small");sub.textContent=`${a[1]}°, ${a[2]}°`;
  name.append(title,sub);const score=document.createElement("span");score.className="score";score.textContent=(a[3]*100).toFixed(1);
  b.append(rank,name,score);b.onclick=()=>{world.pointOfView({lat:a[1],lng:a[2],altitude:.8},900);inspect(a[1],a[2])};li.append(b);list.append(li);
 });
}
renderPlaces();
$("search").addEventListener("input",e=>renderPlaces(e.target.value));
[...new Set(D.quakes.map(q=>q[0]))].sort((a,b)=>b-a).forEach(y=>$("year").add(new Option(y,y)));
function setQuakes(){
 const enabled=$("quakeToggle").checked,year=$("year").value;
 $("year").disabled=!enabled;
 world.pointsData(enabled&&year?D.quakes.filter(q=>q[0]==year):[]);
}
$("quakeToggle").onchange=setQuakes;$("year").onchange=setQuakes;
$("riskToggle").onchange=()=>{if($("riskToggle").checked){ctx.clearRect(0,0,canvas.width,canvas.height);D.risk.forEach((r,k)=>{ctx.fillStyle=colour(r);ctx.fillRect((k%180)*8,(89-Math.floor(k/180))*8,8,8)});world.globeImageUrl(canvas.toDataURL())}else{world.globeImageUrl("https://unpkg.com/three-globe/example/img/earth-blue-marble.jpg")}};
$("reset").onclick=()=>world.pointOfView({lat:10,lng:120,altitude:2.1},900);
$("autoRotate").onclick=()=>{rotation=!rotation;world.controls().autoRotate=rotation;$("autoRotate").textContent=rotation?"Pause rotation":"Resume rotation"};
fetch("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson")
 .then(r=>r.json()).then(geo=>world.polygonsData(geo.features)
 .polygonCapColor(()=>"rgba(0,0,0,0)").polygonSideColor(()=>"rgba(0,0,0,0)")
 .polygonStrokeColor(()=>"rgba(190,220,240,.48)").polygonAltitude(.003)
 .polygonLabel(f=>`<div style="background:#07111f;color:#e8f1fb;padding:5px 8px;border-radius:5px">${f.properties.NAME}</div>`)
 .onPolygonClick((f,e,p)=>check(p))).catch(()=>{$("status").textContent="Map borders unavailable"});
window.addEventListener("resize",()=>world.width(box.clientWidth).height(box.clientHeight));
</script>
</body></html>"""


if __name__ == "__main__":
    main()
