# PCE-MixNet — Recovered classification implementation and verification utilities
Original deposit draft, 16 December 2026 (author approval pending).

## Scope
This software archive provides the recovered classification stage of PCE-MixNet and read-only retrospective verification utilities. It does NOT constitute the complete original pipeline and does not independently reproduce the manuscript headline results. Original data-preparation, imputation, ADASYN and MixUp generation code is not available. Final selected hyperparameters, original split records, prediction probabilities and controlled ablation artifacts have not been recovered. The classification notebook loads a pre-generated augmented CSV; this is not evidence of leakage-free evaluation.

## Contents
- code/PCE_MixNet_Recovered_Classification_Source.ipynb: source-only derivative of the archived classification notebook. All cell source text and order are preserved; historical outputs, execution counts and metadata have been cleared. Original file hash is in source_provenance.txt.
- audit_tools/recover_evidence.py: extracts existing fold metrics, confusion counts and conditional statistical checks. Requires the intact historical notebook (with its original outputs) and the Step 18 manuscript, separately retained by the authors.
- audit_tools/audit_recovered_csvs.py: reconstructs a candidate split and checks exact overlaps and aggregated metric consistency. Requires the two separately retained historical CSVs.
- requirements_audit.txt: pinned versions used in the retrospective audits, NOT the original classification environment.
- classification_dependencies_unpinned.txt: package names identified from the recovered classification code; exact historical versions are unknown.

The classification notebook was archived, not re-run. To inspect it, use a notebook viewer. It reads /content/diabetes_augmented_full_pipeline.csv in a Colab-style location. Executing the notebook would train models and may overwrite outputs; this archive does not assert successful execution. Its exact historical version/environment is unknown. The author must review code, permission, license, collaborators and data-access terms before public deposit.

## Verification utilities
For the recovered CSV audit (requires the two saved CSV inputs, not included):
```bash
python -m pip install -r requirements_audit.txt
python audit_tools/audit_recovered_csvs.py diabetes_augmented_full_pipeline.csv model_metrics_comparison.csv check_csv
```
For the archived notebook/manuscript audit:
```bash
python audit_tools/recover_evidence.py manuscript.docx archived_notebook_with_outputs.ipynb check_notebook
```
No model fitting or prediction occurs in these verification utilities. The notebook and metrics may come from different historical runs. The audit does not independently verify the manuscript results. The author retains the separate private evidence package.
