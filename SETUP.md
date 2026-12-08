# Project Setup Guide

## 1. Prerequisites

- Google account
- Google Colab
- Google Drive
- Access to the authorised Real_Estate_DMS project folder

## 2. Download the Project

Download the source notebook from this GitHub repository once it is available.

Obtain the supporting project files from the project team through Google Drive.

## 3. Google Drive Folder Structure

Place the Real_Estate_DMS folder directly inside My Drive.

```
MyDrive/
└── Real_Estate_DMS/
    ├── annotated_dataset/
    ├── database/
    │   └── tenancy_database.db
    ├── dataset/
    │   └── proposals/
    ├── models/
    │   ├── spacy_tenancy_ner/
    │   ├── spacy_tenancy_ner_improved/
    │   ├── spacy_tenancy_ner_v3/
    │   ├── best-model-sf.pt
    │   └── rental_slim_model.joblib
    ├── output/
    └── spacy_dataset_split_v3.json
```

The proposals folder should contain the 39 tenancy agreements used in the project evaluation.

## 4. Install Dependencies

Install the required Python libraries using the notebook installation cells or the requirements.txt file.

```bash
pip install -r requirements.txt
```

## 5. Run the Notebook

Open the project notebook using Google Colab.

Execute the required cells in the following order:

1. Install and import required libraries.
2. Mount Google Drive.
3. Initialise project folders and configuration.
4. Connect to the SQLite database.
5. Load the saved spaCy and Flair models.
6. Perform document preprocessing.
7. Perform rule-based and hybrid entity extraction.
8. Process and validate extracted entities.
9. Initialise database management interfaces.
10. Run document search and retrieval interfaces.
11. Perform model and system evaluation.

## 6. Model Information

| Model | Purpose |
|---|---|
| spacy_tenancy_ner | Original NER prototype |
| spacy_tenancy_ner_improved | Previous model used for comparison |
| spacy_tenancy_ner_v3 | Final spaCy extraction model |
| best-model-sf.pt | Flair NER model |
| rental_slim_model.joblib | Rental price tier classification |

Existing trained models can be loaded directly without retraining.

## 7. Important Execution Notes

- Do not execute all notebook cells automatically.
- Skip historical training cells unless retraining is required.
- Avoid regenerating existing annotated datasets.
- Avoid rerunning Flair database import unless an update is intended.
- Database import operations may overwrite existing manually corrected values.
- Keep a backup of the SQLite database before performing updates.

## 8. Expected System Results

- 39 tenancy agreements
- 39 existing database records
- Nine tenancy entity categories
- Interactive document search
- Exact and similar matching
- Document retrieval with entity highlighting
- Manual record editing
- Model and system evaluation graphs

## 9. Data Privacy

The original documents, database records, annotated datasets and trained models are not included in the public GitHub repository.

Authorised project members must obtain these files separately through controlled Google Drive sharing.

Do not upload confidential tenancy information to the public repository.

## 10. Troubleshooting

### No tenancy documents found

Check that the proposals folder is located inside Real_Estate_DMS/dataset/ and contains the required documents.

### Model not found

Verify that the required saved model exists inside the models folder.

### Database contains zero records

Check the database path and confirm that the existing tenancy_database.db file has been copied correctly.

### Missing Python library

Install the required package and rerun the relevant cell.

### Google Drive access error

Verify Google Drive mounting and file access permissions.
