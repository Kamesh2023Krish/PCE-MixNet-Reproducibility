# Data availability

The manuscript reports the use of the Pima Indians Diabetes Database, comprising 768 records, eight predictor variables and a binary outcome (500 negative and 268 positive). No raw dataset is distributed in this code repository.

## Dataset access

The Pima Indians Diabetes Database is described on the following Kaggle input-data page, which lists the file `diabetes.csv`:

https://www.kaggle.com/mragpavank/pima-indians-diabetes-database/data

This link replaces the previously cited Kaggle URL, which returned a page-not-found error on 21 December 2026. It points to a notebook's input-data page rather than the original dataset repository. Download availability and exact identity with the historical research CSV have not been independently verified.

## Input preparation

Obtain the original, unaugmented dataset from an authorized source and check its applicable access and redistribution terms. If the downloaded version uses a different file format or column names, convert it to CSV and map the columns to the following schema without changing the original observations:

```text
Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome
```

Use integer outcome labels: 0 for negative and 1 for positive. Save the file locally as `data/diabetes.csv`. Confirm that the file contains 768 records and the expected class counts before running the code. Retain the source version, acquisition date, input checksum and details of any format conversion. The implementation records a SHA-256 checksum of the actual input file for each new run.

Do not substitute an augmented dataset for the original input, or upload identifiable patient information or data for which redistribution is not authorized. Any newly generated predictions, split records, and fitted artifacts should be reviewed for privacy and sharing permissions before public release.
