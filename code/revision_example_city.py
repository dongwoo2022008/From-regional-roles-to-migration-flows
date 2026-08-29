# -*- coding: utf-8 -*-
"""Revision R2-4 (Reviewer 2, comment 4), auxiliary illustration:
a mid-sized municipality's role-specific exchange balances, showing that the
same municipality can face different directions towards different strata.
Case: Cheongju (panel 43110, low-mobility anchor; named in Table 1).
E = 100*(inflow_to_city - outflow_from_city)/(gross), pooled 2006-2025,
computed against all municipalities of each role (self excluded)."""
import csv, numpy as np, json
ROLES=['SUP','ANC','OUT','ESC','LAND','HTR']; RIDX={r:i for i,r in enumerate(ROLES)}
ENGROLE={'Supplier-return':'SUP','Low-mobility anchor':'ANC','Gradual outflow':'OUT',
         'Escalator':'ESC','Landing zone':'LAND','High-turnover reception':'HTR'}
Z=np.load('/home/claude/paper4_work/outputs/muni_matrices.npz')
A=Z['A_age'].sum(axis=0); panel=list(Z['panel'])
static={int(r['panel_code']):ENGROLE[r['role']] for r in
        csv.DictReader(open('/home/claude/paper4_work/data/role_assignment_229.csv',encoding='utf-8-sig'))}
labels=np.array([RIDX[static[c]] for c in panel]); idx={c:i for i,c in enumerate(panel)}
CITY=43110  # Cheongju
i=idx[CITY]; out={'city':CITY,'role':ROLES[labels[i]],'exchange':{}}
for r in range(6):
    j=np.where(labels==r)[0]; j=j[j!=i]
    inn=int(A[j,i].sum()); o=int(A[i,j].sum()); T=inn+o
    out['exchange'][ROLES[r]]={'E_into_city':round(100*(inn-o)/T,1),'gross':T}
print(json.dumps(out,indent=1))
json.dump(out,open('/home/claude/paper4_work/outputs/revision_example_city.json','w'),indent=1)
