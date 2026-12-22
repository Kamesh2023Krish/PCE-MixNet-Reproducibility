# Source provenance and historical verification

The two author-uploaded notebooks are preserved as source-only public copies. Every cell source, type and order is unchanged. Saved outputs and execution counts were cleared and notebook metadata replaced with minimal Python 3 metadata. The intact uploaded files remain private. No model code was reconstructed or replaced.

## PCE_MixNet_Augmentation.ipynb

- Original upload: `AGUMENTATION_code (1).ipynb`
- SHA-256 of intact upload: `5e15df819d90be3004350522366f47fe79da69ee551672c42aae3ced69d780f2`
- Cells preserved: 7 (including markdown and empty cells)
- Main replay cell: zero-based index 3
- SHA-256 of main cell UTF-8 source text: `17aba57141e2b10fd15870d20c66bcd8dcfebe190cbc84fbb0b33d64bc0b10ff`

## PCE_MixNet_Classification.ipynb

- Original upload: `Contrastive_Ensemble_(PCE_MixNet)_pipeline (3).ipynb`
- SHA-256 of intact upload: `1ca835891eeb8ac7dea519136095b8665f20d584d3de23b4865ffa45baae660d`
- Cells preserved: 42 (including markdown and empty cells)
- Main replay cell: zero-based index 0
- SHA-256 of main cell UTF-8 source text: `9558704d4584395ed31162263183eb98efe6fef0f299422d4431619d6dd04791`

## Historical replay evidence (21 December 2026)

The author-supplied augmentation replay reported 768 raw records, 614 initial training records, 794 after ADASYN (400 negative / 394 positive), and 2,500 rows after repetition with 44 polynomial predictors plus the outcome. The regenerated augmented CSV had the same SHA-256 as the archived CSV. The archived hash was independently confirmed during packaging. See DATA_AVAILABILITY.md.

The author-supplied classification replay log reports completion of main cell 0, with ensemble TN=244, FP=11, FN=11, TP=234 (478/500 = 95.6% accuracy) and AUC 0.9867. The AUC was transcribed from the log, not independently recalculated from original prediction probabilities. The manuscript reported 97.0% accuracy and AUC 0.9966; the replay did not reproduce those values. These are historical diagnostic results, not valid independent evaluation.

## Limitations

- The original augmentation code independently shuffles features without applying the same permutation to labels, causing feature-label misalignment. It duplicates observations to reach 2,500 rows and contains no MixUp in the main augmentation cell.
- The archived augmented table contains 794 unique complete rows. Reapplying the original classification split settings during packaging confirmed that 457 of 500 test feature rows occur in the training split. This overlap prevents an independent-patient interpretation.
- Encoder and PCA representations are fitted before classifier-level CV; they are not refitted within each tuning fold. The ensemble refits its base learners on the full embedding, whereas standalone KNN and MLP use PCA-reduced embeddings.
- Exact historical dependency versions and execution state are unknown; the original encoder does not fix all random seeds. Later exploratory notebook cells, statistical claims and historical ablations have not been fully verified.
- An independent evaluation requires correctly aligned labels, training-only augmentation and fold-specific fitting with untouched original-record validation/test data. This source archive does not contain a corrected implementation. The manuscript should be reconciled with actual source and evidence before resubmission.

## Packaging checks

All source cells were compared exactly against the two uploaded notebooks. Python code cells were syntax-parsed except the original IPython shell-install cell. Archived CSV hash, row counts and training/test feature overlap were checked privately. Package checksums were generated. Model training and full notebook execution were not rerun during packaging.
