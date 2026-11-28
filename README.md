# Pulmonary CT Analysis

Lung-opacity segmentation and controlled synthetic-opacity refinement in chest CT.

Author: Manogna Naidu Neerukattu · GitHub: [manognanaidun](https://github.com/manognanaidun)

**Status: repository preparation draft.** This combines an earlier 2D code snapshot with later extension scripts and reviewed result tables. The full latest 3D implementation and weights are not included. End-to-end reproduction has not been verified. This is research software; clinical hemorrhage detection, pathology differentiation, and outcome prediction have not been established.

## Experiments

- Compact 2D U-Net comparisons: CT alone, CT plus supplied lung mask, and CT plus supplied lung mask and boundary distance; three seeds.
- Later 3D Swin-inspired and anatomical experiments are documented in the reviewed results; their complete model source remains to be imported.
- Frozen synthetic-opacity refinement: twelve variants across two development cases. These are repeated measurements within two cases.
- Separate 2D automatic-lung downstream sensitivity check.

## Reviewed findings

| Synthetic metric | Baseline | Fixed refinement |
| --- | ---: | ---: |
| Insertion coverage | 40.23% | 53.22% |
| Added-prediction Dice | 0.469 | 0.591 |
| Synthetic-union Dice | 0.607 | 0.621 |

The separate 2D infection experiment scored mean Dice 0.688 with supplied lung masks and 0.495 with automatic masks. Main anatomical 3D experiments still require supplied masks. Previously evaluated reserved cases must not be described as untouched independent test data. No independent external performance validation is established.

Read [methods and results](docs/RESULTS_AND_METHODS.md), [review decisions](docs/AUDIT_DECISIONS.md), and [readiness report](docs/REPOSITORY_READINESS.md) before interpreting these numbers.

## Layout

| Path | Contents |
| --- | --- |
| `Code/` | Preserved project scripts; incomplete latest 3D dependencies |
| `results/tables/` | Reviewed quantitative tables |
| `docs/` | Methods, split record, source inventory, and remaining work |
| `LICENSE` | MIT terms for original software and documentation |
| `NOTICE.md` | Copyright and licensing scope |
| `THIRD_PARTY_NOTICES.md` | Provenance status and attribution requirements |
| `CITATION.cff` | Software citation metadata |

## Setup and reproduction status

Use an isolated Python environment. `Code/requirements-current.txt` is the historical environment snapshot, not a tested portable installation specification. Some scripts contain machine-specific locations and fixed run names. Do not assume that installing that snapshot makes all experiments runnable.

The latest complete source archive, correct checkpoints, separately obtained source data and verified provider access instructions are needed for end-to-end reproduction. Missing local imports are listed in the readiness report. No replacement models or results have been fabricated to fill these gaps.

Raw scans, masks, prepared arrays and weights are excluded from this draft. Public redistribution of data and derived images requires checking their original terms.

## License and citation

Original project software and accompanying documentation are offered under the [MIT License](LICENSE), subject to the scope in [NOTICE.md](NOTICE.md). Third-party terms remain applicable. Please use the citation metadata if building on this work. No paper DOI or publication status is claimed.
