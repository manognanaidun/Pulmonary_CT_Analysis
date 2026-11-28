# Locked results supplement

Open RESULTS_AND_METHODS.md for the final supported narrative and SLIDE_OUTLINE.md for presentation content. Figures are provided in PNG and PDF; original illustrative overlays are PNG. Tables retain every benchmark row. Code contains the extension scripts, not the full earlier research project.

This supplement locks the available experimental version. It is NOT the complete earlier research archive, a new training run, an independent test, a real hemorrhage dataset or a completed external RICORD evaluation.

## Remaining evidence check

Run `python collect_final_evidence.py --root "YOUR_PROJECT_ROOT"` using the project's Python interpreter. This reads saved results and creates a small review bundle under Final_Deliverables. It does not train models, change parameters, modify old outputs or copy raw CT/checkpoints. Upload the resulting ZIP for the final split-history and saved-prediction review. A static search for reserved IDs is only a review aid and does not prove which files were previously used.

For the package: arithmetic checked against the available benchmark log; all 12 pairs present. Saved overlays are illustrative and have not been independently recomputed from patient arrays here. Patient-level figures in the older project remain outside this package's verification scope.
