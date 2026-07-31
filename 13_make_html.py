'''
INTERACTIVE HTML EXPLORER (SCA_13 / explorer.html) - fully OFFLINE (no folium/CDN,
works on the boat from file://).
Builds explorer.html in this folder:
  - clickable MAP (basemap rendered here from the SCARIBOS grid): every
    cross-section is a clickable line, the dashed rectangle = "full domain"
  - top toggle: SCARIBOS | GLORYS
  - bottom buttons: the 3 selected periods + "NOW - GLORYS forecast"
  - right: gallery of all matching figures/animations, click = fullscreen
HOW IT FINDS CONTENT (this is how you add future analyses):
  it scans plots/*.png and animations/*.mp4|gif and parses the filename:
    MODEL_NN_anything[_SECTIONNAME][_YYYY-MM-DD_to_YYYY-MM-DD].png
  - MODEL: GLO / SCA (MATCH = shown for both)
  - SECTIONNAME (e.g. SCA02mid, GLO01west, CKC): attaches it to that line;
    no section name -> attached to the full domain
  - period suffix -> shown only for that period; no period -> shown always
  So: save any new figure with this naming and RERUN THIS SCRIPT. That is all.
'''
#%% imports and settings
import re
import json
import numpy as np
import matplotlib.pyplot as plt
import cmocean
import config as cf
import tools as tl

OUT_HTML = cf.BASE / 'explorer.html'
BASEMAP  = cf.PLOTS / 'HTML_00_basemap.png'
NOW_LABEL = 'NOW - GLORYS forecast'

ALL_SECTIONS = {**cf.GLO_SECTIONS, **cf.SCA_SECTIONS, **cf.CKC_SECTION}
SEC_MODEL = {**{k: 'GLO' for k in cf.GLO_SECTIONS},
             **{k: 'SCA' for k in cf.SCA_SECTIONS},
             **{k: 'SCA' for k in cf.CKC_SECTION}}

#%% 1. basemap PNG with EXACT linear pixel <-> lon/lat mapping
g = tl.sca_grid()
lats = [v[i] for v in ALL_SECTIONS.values() for i in (0, 2)]
lons = [v[i] for v in ALL_SECTIONS.values() for i in (1, 3)]
x0 = min(min(lons), cf.ISLAND_BOX[0]) - 0.12
x1 = max(max(lons), cf.ISLAND_BOX[1]) + 0.12
y0 = min(min(lats), cf.ISLAND_BOX[2]) - 0.12
y1 = max(max(lats), cf.ISLAND_BOX[3]) + 0.12

mlat = np.deg2rad(0.5 * (y0 + y1))
fig = plt.figure(figsize=(9, 9 * (y1 - y0) / ((x1 - x0) * np.cos(mlat))))
ax = fig.add_axes([0, 0, 1, 1])          # axes fill figure -> linear mapping
ax.pcolormesh(g['lon'], g['lat'], g['h'], cmap=cmocean.cm.ice, shading='auto')
ax.contour(g['lon'], g['lat'], g['h'], levels=[150, 500, 1000, 2000],
           colors='w', linewidths=0.35, alpha=0.7)
# land: model mask sandy everywhere (keeps Venezuela), Curacao shapefile on top
ax.contourf(g['lon'], g['lat'], (~g['mask']).astype(float), levels=[0.5, 1.5],
            colors=[tl.SAND])
tl.draw_curacao(ax)
ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
ax.set_xticks([]); ax.set_yticks([])
fig.savefig(BASEMAP, dpi=170)            # NO bbox_inches -> mapping stays exact
plt.close(fig)
print(f'basemap saved, extent lon [{x0:.3f}, {x1:.3f}] lat [{y0:.3f}, {y1:.3f}]')

def to_pct(lat, lon):
    return [round((lon - x0) / (x1 - x0) * 100, 3),
            round((y1 - lat) / (y1 - y0) * 100, 3)]     # [left%, top%]

sections_js = {}
for nm, (a1, o1, a2, o2) in ALL_SECTIONS.items():
    sections_js[nm] = dict(p1=to_pct(a1, o1), p2=to_pct(a2, o2), model=SEC_MODEL[nm])
box_js = dict(tl=to_pct(cf.ISLAND_BOX[3], cf.ISLAND_BOX[0]),
              br=to_pct(cf.ISLAND_BOX[2], cf.ISLAND_BOX[1]))

#%% 2. scan plots/ and animations/ -> manifest
period_re = re.compile(r'(\d{4}-\d{2}-\d{2})_to_(\d{4}-\d{2}-\d{2})')
items = []
for folder, kinds in [(cf.PLOTS, {'.png': 'img'}),
                      (cf.ANIM, {'.mp4': 'vid', '.gif': 'img'})]:
    for f in sorted(folder.iterdir()):
        if f.name.startswith('.') or f.suffix.lower() not in kinds: continue
        if f.name.startswith('HTML_'): continue
        model = f.name.split('_')[0]
        if model not in ('GLO', 'SCA', 'MATCH'): continue
        mper = period_re.search(f.name)
        period = f'{mper.group(1)}_to_{mper.group(2)}' if mper else None
        target = 'domain'
        for nm in ALL_SECTIONS:
            if nm in f.name: target = nm; break
        if target == 'domain' and 'CKC' in f.name:
            target = list(cf.CKC_SECTION)[0]
        title = f.stem
        title = period_re.sub('', title).strip('_').replace('_', ' ')
        items.append(dict(file=f'{folder.name}/{f.name}', kind=kinds[f.suffix.lower()],
                          model=model, target=target, period=period, title=title))
print(f'{len(items)} figures/animations found')

periods_js = ([dict(id=f'{p[0]}_to_{p[1]}', label=f'{p[0]} to {p[1]}', model='SCA')
               for p in cf.PERIODS] +
              [dict(id='NOW', label=NOW_LABEL, model='GLO')])

#%% 3. write explorer.html
HTML = r'''<!DOCTYPE html><html><head><meta charset="utf-8">
<title>SCARIBOS expedition explorer</title><style>
:root{--bg:#0d1b2a;--panel:#1b263b;--card:#243b55;--acc:#ff7b54;--tx:#e0e6ef}
*{box-sizing:border-box} body{margin:0;font-family:Helvetica,Arial,sans-serif;
background:var(--bg);color:var(--tx)}
header{display:flex;align-items:center;gap:18px;padding:10px 18px;background:var(--panel)}
header h1{font-size:17px;margin:0;font-weight:600}
.toggle button{background:var(--card);color:var(--tx);border:1px solid #3a5378;
padding:6px 16px;cursor:pointer;font-size:13px}
.toggle button:first-child{border-radius:6px 0 0 6px}
.toggle button:last-child{border-radius:0 6px 6px 0}
button.on{background:var(--acc);color:#111;font-weight:700}
#layout{display:flex;height:calc(100vh - 108px)}
#mapwrap{position:relative;flex:0 0 44%;margin:12px;border-radius:10px;overflow:hidden}
#mapwrap img{width:100%;height:100%;object-fit:fill;display:block}
#overlay{position:absolute;inset:0;width:100%;height:100%}
.sec{stroke-width:1.1;cursor:pointer;stroke:#ffd166}
.sec.dim{stroke:#8aa0bd;opacity:.55}
.sec.sel{stroke:var(--acc);stroke-width:2}
.seclab{font-size:2.6px;fill:#fff;cursor:pointer;paint-order:stroke;stroke:#0008;stroke-width:.6px}
#dom{fill:none;stroke:#fff;stroke-dasharray:2 1.4;stroke-width:.7;cursor:pointer;opacity:.8}
#dom.sel{stroke:var(--acc);stroke-width:1.4;opacity:1}
#gal{flex:1;overflow-y:auto;padding:12px;display:grid;
grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:12px;align-content:start}
.card{background:var(--card);border-radius:10px;padding:8px;cursor:pointer}
.card img,.card video{width:100%;border-radius:6px;background:#fff}
.card p{margin:6px 2px 2px;font-size:12px;color:#c6d2e4}
footer{display:flex;gap:8px;align-items:center;padding:10px 18px;background:var(--panel)}
footer span{font-size:12px;color:#93a7c4;margin-right:6px}
footer button{background:var(--card);color:var(--tx);border:1px solid #3a5378;
border-radius:6px;padding:6px 14px;cursor:pointer;font-size:12px}
#crumb{margin-left:auto;font-size:12px;color:#93a7c4}
#lb{display:none;position:fixed;inset:0;background:#000d;z-index:9;
align-items:center;justify-content:center;flex-direction:column}
#lb img,#lb video{max-width:94vw;max-height:88vh;border-radius:8px}
#lb p{color:#fff;font-size:13px}
#empty{grid-column:1/-1;color:#93a7c4;font-size:13px;padding:30px;text-align:center}
</style></head><body>
<header><h1>SCARIBOS &amp; GLORYS - Curacao expedition explorer</h1>
<div class="toggle"><button id="bSCA" onclick="setModel('SCA')">SCARIBOS</button
><button id="bGLO" onclick="setModel('GLO')">GLORYS</button></div></header>
<div id="layout">
 <div id="mapwrap"><img src="plots/HTML_00_basemap.png">
  <svg id="overlay" viewBox="0 0 100 100" preserveAspectRatio="none"></svg></div>
 <div id="gal"></div>
</div>
<footer><span>period:</span><div id="perbtns" style="display:flex;gap:8px"></div>
<div id="crumb"></div></footer>
<div id="lb" onclick="this.style.display='none'"></div>
<script>
const ITEMS=__ITEMS__, SECTIONS=__SECTIONS__, BOX=__BOX__, PERIODS=__PERIODS__;
let state={model:'SCA', period:PERIODS[0].id, target:'domain'};
function setModel(m){state.model=m;
 if(m==='GLO') state.period='NOW';
 else if(state.period==='NOW') state.period=PERIODS[0].id;
 if(state.target!=='domain' && SECTIONS[state.target].model!==m) state.target='domain';
 render();}
function setPeriod(id){state.period=id;
 state.model = PERIODS.find(p=>p.id===id).model; 
 if(state.target!=='domain' && SECTIONS[state.target].model!==state.model) state.target='domain';
 render();}
function setTarget(t){state.target=t;
 if(t!=='domain'){const m=SECTIONS[t].model;
  if(m!==state.model){state.model=m;
   state.period = (m==='GLO') ? 'NOW'
     : (state.period==='NOW' ? PERIODS[0].id : state.period);}}
 render();}
function show(it){const lb=document.getElementById('lb');
 lb.innerHTML = (it.kind==='vid'
   ? `<video src="${it.file}" controls autoplay loop></video>`
   : `<img src="${it.file}">`) + `<p>${it.title}</p>`;
 lb.style.display='flex';}
function render(){
 document.getElementById('bSCA').className = state.model==='SCA'?'on':'';
 document.getElementById('bGLO').className = state.model==='GLO'?'on':'';
 // period buttons
 const pb=document.getElementById('perbtns'); pb.innerHTML='';
 for(const p of PERIODS){const b=document.createElement('button');
  b.textContent=p.label; b.className = state.period===p.id?'on':'';
  b.onclick=()=>setPeriod(p.id); pb.appendChild(b);}
 // map overlay
 const sv=document.getElementById('overlay'); sv.innerHTML='';
 const r=document.createElementNS('http://www.w3.org/2000/svg','rect');
 r.setAttribute('x',BOX.tl[0]); r.setAttribute('y',BOX.tl[1]);
 r.setAttribute('width',BOX.br[0]-BOX.tl[0]); r.setAttribute('height',BOX.br[1]-BOX.tl[1]);
 r.id='dom'; if(state.target==='domain') r.classList.add('sel');
 r.onclick=()=>setTarget('domain'); sv.appendChild(r);
 for(const [nm,s] of Object.entries(SECTIONS)){
  const l=document.createElementNS('http://www.w3.org/2000/svg','line');
  l.setAttribute('x1',s.p1[0]); l.setAttribute('y1',s.p1[1]);
  l.setAttribute('x2',s.p2[0]); l.setAttribute('y2',s.p2[1]);
  l.classList.add('sec');
  if(s.model!==state.model) l.classList.add('dim');
  if(state.target===nm) l.classList.add('sel');
  l.onclick=()=>setTarget(nm);
  const t=document.createElementNS('http://www.w3.org/2000/svg','text');
  t.setAttribute('x',(s.p1[0]+s.p2[0])/2+0.8); t.setAttribute('y',(s.p1[1]+s.p2[1])/2);
  t.classList.add('seclab'); t.textContent=nm; t.onclick=()=>setTarget(nm);
  sv.appendChild(l); sv.appendChild(t);}
 // gallery
 const gal=document.getElementById('gal'); gal.innerHTML='';
 const per = state.period==='NOW' ? null : state.period;
 const hits = ITEMS.filter(it =>
   (it.model===state.model || it.model==='MATCH') &&
   it.target===state.target &&
   (it.period===null || it.period===per));
 document.getElementById('crumb').textContent =
   `${state.model} | ${state.target} | ${PERIODS.find(p=>p.id===state.period).label} | ${hits.length} items`;
 if(!hits.length){gal.innerHTML='<div id="empty">nothing here (yet) - run the '+
   'matching scripts for this selection, or click another line / period</div>'; return;}
 for(const it of hits){const c=document.createElement('div'); c.className='card';
  c.innerHTML = (it.kind==='vid'
    ? `<video src="${it.file}" muted loop onmouseover="this.play()" onmouseout="this.pause()"></video>`
    : `<img src="${it.file}" loading="lazy">`) + `<p>${it.title}</p>`;
  c.onclick=()=>show(it); gal.appendChild(c);}
}
render();
</script></body></html>'''

html = (HTML.replace('__ITEMS__', json.dumps(items))
            .replace('__SECTIONS__', json.dumps(sections_js))
            .replace('__BOX__', json.dumps(box_js))
            .replace('__PERIODS__', json.dumps(periods_js)))
OUT_HTML.write_text(html)
print(f'wrote {OUT_HTML.name} - open it in any browser (works offline).')
print('To add a future analysis: save the figure to plots/ or animations/ using the '
      'MODEL_NN_name[_SECTION][_period] naming, then rerun this script.')

# %%
