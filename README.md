# PCE-MixNet: Original research source notebooks

**Manuscript:** PCE-MixNet: A Probabilistic Contrastive Ensemble Framework for Enhanced Diabetes Prediction  
**Manuscript authors:** Kameshwaran G and Krishnamoorthy A  
**Software author:** Kameshwaran G

This source archive is prepared for the manuscript's code-availability deposit. It contains the two recovered original notebooks with every source cell preserved in its original order. Saved notebook outputs have been removed. No reconstructed algorithm, replacement model, raw dataset or augmented dataset is included.

**Research status:** The original augmentation source was replayed and regenerated the archived augmented CSV with an exact SHA-256 match. The classification replay completed, but did not reproduce the manuscript's reported metrics. Feature-label misalignment and train/test duplication in the historical protocol prevent interpretation as independently validated performance. Read [SOURCE_PROVENANCE.md](SOURCE_PROVENANCE.md) before using the notebooks.

## Files

| File | Purpose |
| --- | --- |
| [PCE_MixNet_Augmentation.ipynb](PCE_MixNet_Augmentation.ipynb) | Original preprocessing, ADASYN, row duplication and polynomial expansion |
| [PCE_MixNet_Classification.ipynb](PCE_MixNet_Classification.ipynb) | Original contrastive encoder, classifiers, grid search, voting and exploratory analyses |
| [requirements.txt](requirements.txt) | Third-party dependency names; historical versions are unknown |
| [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) | Dataset access, schema and replay hashes |
| [SOURCE_PROVENANCE.md](SOURCE_PROVENANCE.md) | Source identity, replay evidence and limitations |
| [CELL_SHA256SUMS.txt](CELL_SHA256SUMS.txt) | Source text checksums for every notebook cell |
| [SHA256SUMS.txt](SHA256SUMS.txt) | Repository file checksums (excludes itself) |
| [CITATION.cff](CITATION.cff) | Software citation metadata |
| [LICENSE](LICENSE) | MIT license for author-owned software |

## Historical diagnostic replay in Google Colab

These instructions enable inspection of the original workflow. They are not a protocol for independent evaluation.

1. Obtain the unaugmented Pima CSV from an authorized source and save it as `diabetes.csv`, following [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md).
2. Open `PCE_MixNet_Augmentation.ipynb` in Colab. Upload `requirements.txt` and `diabetes.csv` to `/content/`. Run a separate setup cell:

   ```python
   %pip install -r /content/requirements.txt
   %cd /content
   ```

   Restart the runtime if prompted, retaining the input files. Historical package versions are unknown; record actual versions used. Compatibility may vary.
3. Run the **fourth notebook cell** (zero-based index 3), containing `target_rows = 2500` and saving `diabetes_augmented_full_pipeline1.csv`. Do not use the alternative 5,000-row experimental cell.
4. In a separate helper cell, verify the generated CSV hash and copy the file to the input filename expected by the classification notebook. Copying does not change any CSV bytes.

   ```python
   from pathlib import Path
   import hashlib
   import shutil

   p = Path("/content/diabetes_augmented_full_pipeline1.csv")
   expected = "c7f61d65e8303f0bcc36c81185789569d9e45c75bbd0f924281dd88e6181d1e1"
   actual = hashlib.sha256(p.read_bytes()).hexdigest()
   print("Generated SHA-256:", actual)
   if actual != expected:
       raise ValueError("Augmented CSV hash differs; stop exact historical replay.")
   shutil.copyfile(p, "/content/diabetes_augmented_full_pipeline.csv")
   ```

5. Open `PCE_MixNet_Classification.ipynb`. If Colab opens another runtime, install the dependencies there and privately transfer the generated CSV to `/content/diabetes_augmented_full_pipeline.csv`.
6. Run the **first notebook cell** (zero-based index 0). It trains and evaluates the historical models on the augmented table.
7. Later cells contain original exploratory cross-validation, plots and explainability work. Some depend on prior notebook state, retrain the encoder or use version-specific APIs. Full sequential execution has not been established. Inspect individually.

## Integrity check

On Linux/macOS or in Colab, from the extracted repository directory:

```bash
sha256sum -c SHA256SUMS.txt
```

Checksums verify file integrity, not model validity.

## Citation and license

The author-owned software is released under the MIT License. Third-party software and datasets remain subject to their own terms. Cite the associated manuscript and versioned DOI-assigned software record once published. See [CITATION.cff](CITATION.cff). This software is not a clinical diagnostic tool.
