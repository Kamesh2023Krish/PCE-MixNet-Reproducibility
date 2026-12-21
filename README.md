# PCE-MixNet: Recovered code and documented-protocol reconstruction

**Manuscript:** PCE-MixNet: A Probabilistic Contrastive Ensemble Framework for Enhanced Diabetes Prediction  
**Release status:** proposed author-review package; not a verified reproduction of the historical results.

This repository intentionally distinguishes two codebases:

1. `legacy/` — source-only recovered classification notebook, original-source provenance and retrospective verification utilities. The notebook consumes an already augmented CSV. It is historical evidence of the available implementation, **not** proof of the original upstream pipeline, leakage prevention, or the reported results. Its historical outputs are not included.
2. `pce_mixnet.py` — a **new**, executable reconstruction of the protocol described in the revised Step 18 manuscript. It implements the missing stages from the documented methodology, fixes fold-level fitting and implements the documented selective-PCA soft voting. It has not been run on the research dataset here. It does not retrospectively establish that historical results were produced by the reconstructed workflow.

Read [METHOD_AND_PROVENANCE.md](METHOD_AND_PROVENANCE.md) before interpreting or citing this archive. The original augmentation-generation implementation, exact original partitions, prediction probabilities, some final selected parameters, and controlled historical ablation artifacts remain unavailable.

## Files
| File | Purpose |
|---|---|
| pce_mixnet.py | End-to-end reconstruction: preprocessing, augmentation, representation, tuning, ensemble, evaluation, logging, optional XAI and ablations |
| config.json | Explicit candidate grids, parameters and reconstruction decisions |
| requirements.txt | Proposed pinned dependency environment (not the verified historical environment) |
| Run_PCE_MixNet_Colab.ipynb | Optional notebook launcher for the new implementation |
| tests/test_protocol.py | Synthetic, data-free software/unit checks |
| METHOD_AND_PROVENANCE.md | Manuscript mapping, differences, limitations |
| DATA_AVAILABILITY.md | Data instructions; no dataset included |
| legacy/ | Recovered source-only notebook and audit utilities, separate from reconstruction |

No future, unpublished enhancement code or patient dataset is included. No historical metrics are hard-coded or asserted to have been reproduced.

## Installation (proposed Python 3.10 or 3.11)

Download or clone the repository, open a terminal in its root, and run:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The packages and versions in requirements.txt target a proposed compatible environment. The full dependency installation and end-to-end execution have not been verified in the archive-preparation environment. Use the emitted run manifest to record actual versions. If versions change, preserve the new environment configuration alongside its results.

## Input dataset

Obtain the original, unaugmented Pima Indians Diabetes Dataset from a source you are allowed to use. Save the CSV at `data/diabetes.csv`. The script checks the required columns, 768 rows and original class counts. See DATA_AVAILABILITY.md. Do not substitute the previously generated augmented CSV in the reconstruction.

## Run

Full protocol (including independent nested 5-fold CV on the original training partition; no use of held-out validation/test in tuning):

```bash
python pce_mixnet.py --data data/diabetes.csv --out outputs/run01
```

The full run is computationally expensive. To run the final holdout workflow with five-fold inner tuning but no independent outer CV:

```bash
python pce_mixnet.py --data data/diabetes.csv --out outputs/holdout01 --skip-nested-cv
```

To additionally generate exploratory original-feature SHAP and LIME outputs:

```bash
python pce_mixnet.py --data data/diabetes.csv --out outputs/xai01 --xai
```

Use `--xai-model "Random Forest"` (or another named base learner) with `--xai` to explain an individual model rather than the ensemble. New component-removal comparisons (same outer partitions, fresh inner tuning; slow) can be requested with `--ablation`. These are new analyses, not recovered historical ablations.

A non-empty output directory is refused to preserve existing evidence. No commands in this README have been executed on the actual research dataset during preparation of this package.

## New run outputs

- `run_manifest.json`: data SHA256, actual software versions, configuration, execution status.
- `original_partitions.csv`, `raw_duplicate_checks.csv`: exact original row indices and partition-overlap diagnostics.
- `final_tuning/`: candidate-fold metrics, split memberships, augmentation counts and selected parameters.
- `nested_cv/`: outer folds, matched predictions, summary mean/SD, exploratory paired t statistics, Bonferroni-adjusted p-values and nominal CIs.
- `validation_metrics.csv`, `test_metrics.csv`, corresponding prediction CSVs: positive-class accuracy/precision/recall/F1/AUC/AP and confusion counts.
- ROC, precision–recall, model-specific confusion matrix images; encoder loss; display PCA and t-SNE images.
- Training-fitted median, percentile bounds, polynomial feature/scaling mapping, latent PCA loadings, MixUp interpolation log, augmented counts.
- `fitted_components/`: preprocessing and estimator components plus encoder state (local output only).
- Optional SHAP/LIME outputs and newly generated ablation metrics.

Outputs are ignored by Git. Review dataset rights, confidentiality and provenance before sharing any row-level predictions or fitted artifacts. The provided script performs retrospective research modeling only; it is not a clinical diagnostic tool.


## License

The author-owned software in this repository is released under the MIT License. See the [LICENSE](LICENSE) file for details.

Third-party software and datasets remain subject to their respective licensing terms.

## Citation and release

Researchers using these reproducibility materials are requested to cite the associated PCE-MixNet manuscript and the corresponding versioned Zenodo software record when available.

