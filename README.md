# From regional roles to migration flows

Replication repository for:

> Kim, D. *From regional roles to migration flows: Testing the life-course division of labour in South Korea, 2006–2025.* (submitted)

The study tests whether the six life-course functional roles measured in the companion study — Kim, D. (2026). *From escalator region to escalator system: The life-course division of labor in South Korea's internal migration, 2006–2025* [Preprint]. Research Square ([repository](https://github.com/dongwoo2022008/From-escalator-region-to-escalator-system)) — organise the direction of the complete origin–destination migration network of South Korea's 229 municipalities (93,950,706 inter-municipal moves, 2006–2025), against 13 pre-specified directional predictions.

## Structure

| Directory | Contents |
|---|---|
| `prespecification/` | Dated pre-specification document (predicted-sign matrix, pair partition, success criterion ≥ 11/13, auxiliary age predictions A1–A3, decision rules) — fixed before any role-to-role flow had been computed. Korean registered original (verbatim) plus an English translation |
| `code/` | Full analysis pipeline and figure scripts (Python 3; numpy, matplotlib) |
| `data/` | Harmonisation crosswalk (`sgg_harmonize_map.csv`) and inherited role assignments from the companion study (fixed inputs; not re-estimated here) — see `data/README.md` |
| `outputs/` | Numerical results: permutation inference, reconfiguration, robustness, effectiveness matrices, role tables, and the tensor build audit (flow-conservation checks of Appendix A) |

## Reproduction order

All analyses run as a single scripted workflow with a fixed random seed (`SEED = 20260716`):

```
code/build_role_flow_tensor.py      # OD register → 6×6×8×20 role-flow tensor (+ build audit)
code/compute_effectiveness.py       # demographic effectiveness E_ij
code/permutation_test.py            # confirmatory test (B = 1000 label permutations, BH-FDR)
code/permutation_age.py             # auxiliary age predictions
code/reconfiguration.py             # RQ2 two-window comparison
code/reconfig_trend.py              # RQ2 annual intensity trend (municipality bootstrap)
code/robustness.py                  # R1 soft allocation · R2 year-matched roles · R3 age subsets
code/make_figures.py  code/make_figure1.py  code/make_figure0b.py
code/make_figure5_combined.py  code/make_figure5.py  code/make_figure_s1.py
```

Intermediate binary caches (`.npz`), manuscript figure files, and the large derived tables (`role_flow_long_static.csv`, `roles_annual_modal.csv`, calibrated `memberships.csv`) are not tracked; all are regenerated deterministically by the pipeline above (fixed seed), and the membership probabilities are produced by the companion study's measurement pipeline.

### Revision analyses (first-round peer review)

Added at the journal's first review round; same seed and permutation count as the main analysis, and explicitly labelled "added during peer review" in the manuscript:

```
code/revision_muni_build.py     # raw files → pooled municipality-level OD matrices (8×229×229; flow-conservation assert)
code/revision_analyses.py       # R4 structure-constrained permutations · R5 hub influence (exclusion, leave-one-out, contribution shares) · FL4 four-level aggregation
code/revision_map_build.py      # dissolves public administrative-dong boundaries to the 229-municipality panel (identical crosswalk; 229/229 one-to-one match asserted)
code/make_figure_map.py         # manuscript Figure 2: study area and six-role choropleth
code/revision_example_city.py   # illustrative role-specific exchange balances for one municipality (Discussion §5.2)
```

Numerical results: `outputs/revision_analyses_result.json`, `outputs/revision_R5_core_channels.json`, `outputs/revision_example_city.json`. Boundary data are fetched at build time from public sources and are not redistributed here: administrative-dong boundaries from [vuski/admdongkor](https://github.com/vuski/admdongkor) (ver20250101, derived from Korean public administrative boundary data) and [Natural Earth](https://www.naturalearthdata.com/) 1:50m admin-0 countries (public domain) for the location inset.

## Data availability

The analysis uses aggregated origin–destination counts of internal migrants by pair of municipalities, year (2006–2025) and age group from the Internal Migration Statistics of Statistics Korea, which are publicly available from the Korean Statistical Information Service (KOSIS, https://kosis.kr). No individual-level records were used. The header of `code/build_role_flow_tensor.py` documents the exact extraction and processing path (raw file layout, harmonisation, exclusion rules) so that researchers can regenerate the analytical dataset from the public source and reproduce the reported analyses.

## Author

Dongwoo Kim — Division of Advanced IT, Baekseok University (dongwoo.kim@bu.ac.kr, ORCID 0000-0003-2219-083X)
