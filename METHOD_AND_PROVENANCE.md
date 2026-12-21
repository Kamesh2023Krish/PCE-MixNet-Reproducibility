# Method-to-code mapping and provenance

## Source material and purpose

Based on the manuscript **PCE_MixNet_Step18_Presentation_References.docx**, especially Algorithm 1, Materials and Methods, implementation/reproducibility clarification and evaluation sections, and the recovered classification notebook retained under legacy/code. The legacy file preserves source cell order and text; outputs and metadata were cleared in the previous recovery. Consult legacy/source_provenance.txt for the historical notebook hash and the limitations of the source-only copy. The new implementation is not recovered original code.

## Documented protocol implemented in the reconstruction

| Stage | Implementation |
|---|---|
| Data | 768 original rows, 8 clinical predictors, binary Outcome (500 negative, 268 positive) |
| Partitions | Stratified 20% test; 20% of remainder validation; seed 42; original row indexing |
| Missing values | Treat zeros in Glucose, BP, SkinThickness, Insulin, BMI as missing; preserve zero pregnancies. Fit median on original fit rows |
| Capping | Training percentiles 1 and 99 after imputation |
| Feature engineering | Degree-two polynomial expansion without bias: 44 features |
| Scaling | StandardScaler fitted to original training-derived 44 features |
| ADASYN | Fit training features only, default 5 neighbors explicitly configured |
| MixUp | Interpolate pairs from post-ADASYN pool; Beta(0.2,0.2); append mixed rows |
| Contrastive encoder | Input 44 → Linear(64) → ReLU → Linear(32); original and independently Gaussian-perturbed views; sigma 0.01; normalize each embedding for similarity; one-directional cross-view cross-entropy; tau 0.5, Adam lr 0.001, 64 batch, 10 epochs |
| PCA | Retain 95% training embedding variance; use only for KNN/MLP |
| Downstream | RF with balanced class weighting; XGB/LGBM scale_pos_weight=3; KNN and MLP as specified in candidate grids |
| Tuning | Five stratified folds, explicit candidate grids equivalent to accuracy-scored GridSearchCV; preprocessing, resampling, MixUp, encoder, PCA all refitted inside each fold |
| Ensemble | Five positive-class probabilities averaged with weight 0.2 each; threshold at 0.5; no stacking |
| Metrics | Positive-class precision, recall, F1; accuracy, ROC-AUC, AP; per-model confusion matrix and saved probabilities |
| Verification | Optional new nested CV and controlled ablations, fold logs, paired summaries and nominal CIs |
| XAI | Full raw-feature-to-probability wrapper, SHAP global/local values and LIME local explanation of ensemble or specified model; polynomial/latent mapping saved separately |

## Explicit reconstruction decisions and important differences

- **Split arithmetic:** actual sklearn two-stage fractional split yields 491 training, 123 validation and 154 test rows (768 total), rather than manuscript's stated 490/124/154. This code follows the documented fractional algorithm rather than forcing the stated counts. The actual historical split remains unknown. No manuscript values have been changed.
- **Imputation:** median as documented in the Step 18 revision, not the older LMeGNB description.
- **MixUp:** historical pair selection, realized synthetic counts and label handling are not recovered. The reconstruction uses independent uniform parent sampling with replacement, allows both same- and cross-class pairs, samples Beta(0.2,0.2), and appends to a fixed target of 2500 training observations (or retains a larger ADASYN pool). Soft targets are logged; downstream binary classifiers use deterministic threshold 0.5. This is one explicit new policy, not an assertion about historical MixUp labels. Same target applied in each fit fold. ADASYN provenance is at partition level; exact ADASYN parent-neighbor lineage is not exposed by the library.
- **Pipeline sequence:** expansion before StandardScaler and all learned preprocessing fitted before training augmentation. Encoder and PCA trained on augmented fit rows only. The legacy notebook instead reads an augmented CSV before initial splitting, fits representation/scaling before CV, and its VotingClassifier refits all base learners on non-PCA embeddings. The reconstruction follows the intended protocol, not the discrepant legacy voting path.
- **Seed handling:** explicit CPU seeding including Python, NumPy, Torch and model random states; fold-derived seeds logged. GPU execution and bitwise determinism across platforms are not asserted.
- **Search:** full documented candidate grids. Select highest mean inner-fold accuracy; ties resolved by first deterministic grid candidate. Held-out validation is an internal assessment of the already chosen configuration, not used to select among grids or to refit. This is a deliberate conservative implementation of validation use; manuscript also describes validation for model selection, whose historical operation is unknown. Test is assessed only after fitting/tuning.
- **Nested CV:** outer five-fold assessment on the original training partition, inner five-fold tuning separately within each outer fit partition. This is a new stricter evaluation design, not proof that Tables 7 and 9 arose from this design. Do not equate inner candidate scores with independently estimated outer performance.
- **Duplicate checking:** split IDs are disjoint before augmentation; exact-feature row overlaps across original partitions are logged using row hashes. Original data may lack unique patient IDs, so person-level independence is not guaranteed. Warnings should be resolved before interpretation.
- **Statistical results:** matched outer fold differences, two-sided paired t-test, nominal Student t 95% interval and Bonferroni correction across five baselines separately for each metric. Cross-validation training sets overlap; tests and intervals are exploratory. Zero-dispersion differences yield missing inferential quantities, not invented p-values. No historical p-value or CI is reconstructed by this new run.
- **Explainability:** SHAP and LIME explain probabilities with original feature names using imputed raw observations and the full prediction function. LIME intervals are not clinical thresholds. PCA components map to latent coordinates; polynomial mappings do not justify inverse-mapping latent attributions to individual clinical features. Associations are not causal. t-SNE of held-out embeddings is for display, not prediction.
- **Ablation:** optional fresh experiments omit one of ADASYN, MixUp, the encoder or selective PCA at a time and retune with common outer folds. Base model comparisons quantify fusion comparison descriptively. No historical controlled ablation is recovered or asserted.
- **Package testing:** only syntax and synthetic/data-free software checks were run in the preparation environment; the proposed pinned environment, model training, ADASYN, XGB/LGBM, SHAP/LIME and final full workflow were not executed here. No new diabetes prediction result has been generated.

## Historical evidence limitations

Original upstream data preparation, augmented sample provenance, exact historical data partitions, final trained estimator selection, per-instance original predictions, complete experimental logs and controlled original ablation results are not recoverable from the manuscript and provided source alone. The new source code cannot validate the reported 97% holdout / 90% cross-validation summaries or historic ROC-AUC/p-value claims without the original evidence. Any future execution of this code produces **new** results that must be reported as new, not substitutes for historical values.

## Publication

An archive DOI identifies deposited files, not verification of numerical claims. Request editorial guidance regarding the unavailable historical source and any access restrictions. Do not describe this archive as the exact original end-to-end code or a successful independent reproduction. Future unpublished extensions not used in this study need not be included.
