# Data availability

The associated manuscript uses the Pima Indians Diabetes Database (768 records, 8 predictor variables, 500 outcome-0 and 268 outcome-1 records). No raw or augmented dataset is redistributed in this code repository.

## Dataset access

Author-provided Kaggle notebook input-data page:

https://www.kaggle.com/mragpavank/pima-indians-diabetes-database/data

This is a notebook input-data reference rather than an authoritative dataset repository. Direct download availability was not independently confirmed in this packaging step. Obtain the unaugmented CSV from an authorized source, observe applicable terms, and record its source, version and access date.

## Original source input

Save the CSV as `/content/diabetes.csv` in Colab, with the following headers and integer outcome labels (0 or 1):

```text
Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome
```

Retain original row order and observations; record any format or header conversion.

## Historical replay checksums

- Raw replay input SHA-256: `c980e5e01dc1c554a358102b773f34b29599d0051ec5cf5b56ad1c6fcb3a23b0`
- Archived and regenerated augmented CSV SHA-256: `c7f61d65e8303f0bcc36c81185789569d9e45c75bbd0f924281dd88e6181d1e1`
- Augmented file shape: 2,500 rows × 45 columns.

The matching generated checksum was reported by the author's replay. The archived file hash was independently confirmed during packaging. The exact historical raw-study CSV bytes have not been established. Identical augmented hashes do not establish correct label alignment or valid independent evaluation. Do not publicly redistribute patient data or row-level predictions without authorization.
