# -*- coding: utf-8 -*-
"""
Revision R2-2: study-area map.
(a) Location of South Korea in East Asia (Natural Earth 50m, public domain).
(b) Choropleth of the six life-course functional roles across the 229
    harmonised municipalities (role_assignment_229.csv; boundaries dissolved
    from the public administrative-dong file, see revision_map_build.py).
Okabe–Ito colour-blind-safe categorical palette; legend ordered by the
four-level functional hierarchy. No in-figure title (caption carries it).
"""
import json, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.lines import Line2D

DATA = '/home/claude/paper4_work/data'
OUT = '/home/claude/paper4_work/outputs'
FIG = '/home/claude/paper4_work/figures'
NE = '/tmp/ne/geojson/ne_50m_admin_0_countries.geojson'

ROLE_COLOR = {   # Okabe–Ito
    'Low-mobility anchor':    '#999999',
    'Gradual outflow':        '#56B4E9',
    'Supplier-return':        '#009E73',
    'Escalator':              '#D55E00',
    'Landing zone':           '#E69F00',
    'High-turnover reception':'#CC79A7',
}
# legend order = four-level functional hierarchy (Level 1 -> Level 4)
LEGEND_ORDER = [   # lowercase 'level' matches Figure 2 (pipeline hierarchy) labels
    ('Low-mobility anchor',     'level 1'),
    ('Gradual outflow',         'level 1'),
    ('Supplier-return',         'level 2'),
    ('Escalator',               'level 3'),
    ('Landing zone',            'level 4'),
    ('High-turnover reception', 'level 4'),
]
LEGEND_LABEL = {  # display labels follow manuscript spelling (en-dash in supplier-return)
    'Supplier-return': 'Supplier–return',
}

role = {}
for r in csv.DictReader(open(f'{DATA}/role_assignment_229.csv', encoding='utf-8-sig')):
    role[int(r['panel_code'])] = r['role']

gm = json.load(open(f'{OUT}/map_geoms_229.json'))

def geom_paths(geom):
    """GeoJSON geometry -> list of (vertices, codes) rings incl. holes as one Path."""
    polys = geom['coordinates'] if geom['type'] == 'MultiPolygon' else [geom['coordinates']]
    verts, codes = [], []
    for poly in polys:
        for ring in poly:
            ring = np.asarray(ring)
            if len(ring) < 3:
                continue
            verts.extend(ring.tolist())
            codes.extend([Path.MOVETO] + [Path.LINETO]*(len(ring)-2) + [Path.CLOSEPOLY])
    if not verts:
        return None
    return Path(np.asarray(verts), codes)

fig = plt.figure(figsize=(7.2, 4.9))
# ---------- (a) East Asia location ----------
axa = fig.add_axes([0.015, 0.10, 0.30, 0.84])
ne = json.load(open(NE, encoding='utf-8'))
for f in ne['features']:
    name = f['properties'].get('ADMIN', '')
    p = geom_paths(f['geometry'])
    if p is None:
        continue
    if name == 'South Korea':
        axa.add_patch(PathPatch(p, facecolor='#4d4d4d', edgecolor='black', lw=0.5, zorder=3))
    else:
        axa.add_patch(PathPatch(p, facecolor='#e8e8e8', edgecolor='#aaaaaa', lw=0.3, zorder=2))
axa.set_xlim(96, 148); axa.set_ylim(16, 52)
axa.set_aspect(1/np.cos(np.deg2rad(34)))
axa.add_patch(Rectangle((124.3, 32.8), 7.6, 6.4, fill=False, edgecolor='black', lw=0.9, zorder=4))
axa.annotate('South Korea', xy=(128.1, 39.4), fontsize=8, ha='center')
axa.set_xticks([100, 120, 140]); axa.set_yticks([20, 30, 40, 50])
axa.set_xticklabels(['100°E', '120°E', '140°E'], fontsize=6.5)
axa.set_yticklabels(['20°N', '30°N', '40°N', '50°N'], fontsize=6.5)
axa.tick_params(length=2, pad=1)
for s in axa.spines.values():
    s.set_linewidth(0.6)
axa.text(0.02, 0.975, '(a)', transform=axa.transAxes, fontsize=10, fontweight='bold', va='top')

# ---------- (b) role choropleth ----------
axb = fig.add_axes([0.33, 0.02, 0.50, 0.96])
for pc_str, geom in gm['municipality'].items():
    p = geom_paths(geom)
    if p is None:
        continue
    axb.add_patch(PathPatch(p, facecolor=ROLE_COLOR[role[int(pc_str)]],
                            edgecolor='white', lw=0.15, zorder=2))
# sido boundaries on top for orientation
for sd, geom in gm['sido'].items():
    p = geom_paths(geom)
    if p is None:
        continue
    axb.add_patch(PathPatch(p, facecolor='none', edgecolor='#333333', lw=0.45, zorder=3))
axb.set_xlim(124.5, 131.3); axb.set_ylim(33.0, 38.8)
axb.set_aspect(1/np.cos(np.deg2rad(36)))
axb.axis('off')
axb.annotate('Seoul', xy=(126.99, 37.55), xytext=(125.15, 38.35), fontsize=8,
             arrowprops=dict(arrowstyle='-', lw=0.6, color='black'), zorder=5)
axb.annotate('Busan', xy=(129.05, 35.18), xytext=(130.10, 34.55), fontsize=8,
             arrowprops=dict(arrowstyle='-', lw=0.6, color='black'), zorder=5)
axb.text(0.02, 0.975, '(b)', transform=axb.transAxes, fontsize=10, fontweight='bold', va='top')

# legend (roles grouped by hierarchy level)
handles, labels = [], []
for rname, lvl in LEGEND_ORDER:
    handles.append(Line2D([0], [0], marker='s', linestyle='', markersize=9,
                          markerfacecolor=ROLE_COLOR[rname], markeredgecolor='#666666',
                          markeredgewidth=0.4))
    labels.append(f'{LEGEND_LABEL.get(rname, rname)}  ({lvl})')
fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.815, 0.5),
           fontsize=8, frameon=False, handletextpad=0.5, labelspacing=1.0,
           title='Functional role', title_fontsize=9, alignment='left')

fig.savefig(f'{FIG}/Fmap_study_area.png', dpi=600, facecolor='white',
            bbox_inches='tight', pad_inches=0.08)
plt.close(fig)
# flatten to RGB
from PIL import Image
im = Image.open(f'{FIG}/Fmap_study_area.png')
if im.mode == 'RGBA':
    bg = Image.new('RGB', im.size, (255, 255, 255))
    bg.paste(im, mask=im.split()[3])
    bg.save(f'{FIG}/Fmap_study_area.png')
print('written', f'{FIG}/Fmap_study_area.png')
