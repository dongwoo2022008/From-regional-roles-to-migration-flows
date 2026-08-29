# -*- coding: utf-8 -*-
"""
Revision R2-2 (Reviewer 2, comment 2): build municipality-level geometry for the
study-area / role map. Dissolves the public administrative-dong boundary file
(vuski/admdongkor, ver20250101, CC BY — derived from MOIS/KOSTAT public data)
to the 229 harmonised panel municipalities using the same crosswalk as
build_role_flow_tensor.py (sgg_harmonize_map.csv).

Output: outputs/map_geoms_229.json  {panel_code: geojson geometry (union)}
        plus sido-level unions for the location panel.
"""
import json, csv
from collections import defaultdict
from shapely.geometry import shape, mapping
from shapely.ops import unary_union

GEO = '/tmp/adm/ver20250101/HangJeongDong_ver20250101.geojson'
DATA = '/home/claude/paper4_work/data'
OUT = '/home/claude/paper4_work/outputs'

# --- harmonisation identical to build_role_flow_tensor.py ---
hm = {}; DROP = set()
for r in csv.DictReader(open(f'{DATA}/sgg_harmonize_map.csv', encoding='utf-8-sig')):
    raw = int(r['raw_code']); pc = r['panel_code'].strip()
    if pc == '': DROP.add(raw)
    else: hm[raw] = int(pc)

panel = set()
role = {}
for r in csv.DictReader(open(f'{DATA}/role_assignment_229.csv', encoding='utf-8-sig')):
    c = int(r['panel_code']); panel.add(c); role[c] = r['role']

def harm(c):
    if c in DROP: return None
    return hm.get(c, c)

g = json.load(open(GEO, encoding='utf-8'))
by_panel = defaultdict(list)
by_sido = defaultdict(list)
unmatched = set()
for f in g['features']:
    p = f['properties']
    sgg = int(p['sgg'])
    pc = harm(sgg)
    geom = shape(f['geometry'])
    by_sido[p['sido']].append(geom)
    if pc is None:
        continue
    if pc not in panel:
        unmatched.add((sgg, pc, p['sidonm'], p['sggnm']))
        continue
    by_panel[pc].append(geom)

print('panel codes with geometry:', len(by_panel), '/ expected 229')
missing = panel - set(by_panel)
print('missing panel codes:', sorted(missing))
print('unmatched sgg codes (in map, not in panel):', sorted(unmatched))
assert len(by_panel) == 229 and not missing and not unmatched, 'geometry-panel mismatch'

geoms = {}
for pc, gs in by_panel.items():
    u = unary_union(gs).simplify(0.0015, preserve_topology=True)
    geoms[pc] = mapping(u)
sido_geoms = {}
for sd, gs in by_sido.items():
    u = unary_union(gs).simplify(0.002, preserve_topology=True)
    sido_geoms[sd] = mapping(u)

json.dump({'municipality': {str(k): v for k, v in geoms.items()},
           'sido': sido_geoms},
          open(f'{OUT}/map_geoms_229.json', 'w'))
print('written', f'{OUT}/map_geoms_229.json')
