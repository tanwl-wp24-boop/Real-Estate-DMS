# Real Estate Document Management System (DMS)


## 🌐 Live Web Application

[![Launch Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://real-estate-dms-v2-vcrunohxnctxca7z7x22id.streamlit.app)

The public demonstration includes:

- Tenancy document management
- Rule-based entity extraction
- Exact and similarity-based search
- SQLite database management
- Document retrieval and entity highlighting
- Original project evaluation results

The public application uses fictional tenancy records to protect confidential information.

The full local implementation additionally supports spaCy V3, Flair NER, Hybrid NER and trained rental classification models.


## Project Overview

The Real Estate Document Management System is an NLP-based application designed to automate the extraction, organisation, classification and retrieval of real estate document information, particularly tenancy agreements.

This project was developed using Python and Google Colab for the BMDS2123 Natural Language Processing assignment.

## System Features

- Image preprocessing and Optical Character Recognition (OCR)
- Document and text preprocessing
- Named Entity Recognition (NER)
- Rule-based and hybrid entity extraction
- Rental price tier classification
- Automatic entity validation
- SQLite database storage
- Duplicate document prevention
- Manual record editing
- Exact and similar entity search
- Document retrieval with colour-coded entity highlighting
- Model and system performance evaluation

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Google Colab | Development and execution environment |
| EasyOCR | Optical Character Recognition |
| OpenCV | Image preprocessing |
| spaCy | Named Entity Recognition |
| Flair | Named Entity Recognition |
| Regular Expressions | Rule-based entity extraction |
| TF-IDF | Text feature extraction |
| Logistic Regression | Rental price classification |
| SQLite | Database management |
| Pandas | Data processing |
| Matplotlib | Performance visualisation |
| ipywidgets | Interactive user interfaces |

## System Workflow

1. Document collection
2. Image and text preprocessing
3. Named Entity Recognition
4. Rule-based and hybrid extraction
5. Entity validation
6. Database storage and integration
7. Document search and retrieval
8. Entity highlighting
9. Performance evaluation

## Extracted Entity Categories

The system extracts nine main tenancy features:

- OWNER_NAME
- TENANT_NAME
- PROPERTY_ADDRESS
- PROPERTY_TYPE
- MONTHLY_RENT
- DEPOSIT
- TENANCY_DURATION
- TENANCY_START
- TENANCY_END

## Model Development

Three versions of the spaCy NER model were developed:

| Model | Description |
|---|---|
| spaCy V1 | Initial prototype trained using manually created examples |
| spaCy V2 | Custom NER model trained using an annotated dataset |
| spaCy V3 | Pretrained spaCy model with corrected BIO annotations, dataset splitting and early stopping |

Flair NER and rule-based extraction were also implemented to support document information extraction.

## Performance Evaluation

| Evaluation Metric | Result |
|---|---:|
| Total tenancy documents | 39 |
| Previous spaCy extraction coverage | 58.97% |
| spaCy V3 extraction coverage | 62.39% |
| Final database entity coverage | 76.92% |
| spaCy V3 precision | 55.56% |
| spaCy V3 recall | 45.45% |
| spaCy V3 F1-score | 50.00% |
| Functional tests passed | 6/6 |
| Functional test pass rate | 100% |

Extraction coverage measures populated entity fields rather than prediction accuracy. The spaCy V3 evaluation uses a provisional chunk-level test split.

### Entity Extraction Coverage

![Entity Extraction Coverage](final_entity_coverage.png)

### spaCy Model Comparison

![spaCy Model Comparison](spacy_v3_comparison.png)

### spaCy V3 Entity Performance

![Entity Performance](spacy_v3_entity_scores.png)

### Training Loss

![Training Loss](spacy_v3_training_loss.png)

### Search Response Time

![Search Response Time](search_response_time.png)

### Functional Testing

![Functional Testing](functional_testing_results.png)

## System Requirements

- Google Colab
- Python
- Google Drive
- Required Python libraries
- Trained NER models
- Tenancy agreement dataset
- SQLite database

## How to Run

1. Obtain the final project notebook and authorised supporting files.
2. Open the notebook in Google Colab.
3. Install and import the required libraries.
4. Mount Google Drive.
5. Initialise the project configuration and database connection.
6. Load the saved NER models.
7. Execute the extraction, database and retrieval sections in order.
8. Run the evaluation sections.

Retraining existing models is not required for normal system operation. Historical training and database import cells should only be executed when necessary.

## Data Privacy

Original tenancy agreements, annotated datasets, extracted personal information and database records are excluded from this public repository to protect personal information.

Supporting datasets and trained models are maintained separately in controlled storage for authorised project members.

## Limitations

- Variation in tenancy agreement formats.
- Limited annotated training data.
- Difficulty recognising some tenancy dates.
- Potential OCR and entity extraction errors.
- Provisional chunk-level model evaluation.
- Manual correction may be required for inaccurate or missing entities.

## Future Improvements

- Expand and improve the annotated dataset.
- Improve NER precision, recall and F1-score.
- Improve tenancy date extraction.
- Conduct independent document-level model evaluation.
- Develop a standalone web-based user interface.
- Improve document processing and classification performance.

## Contributors

BMDS2123 Natural Language Processing Group Assignment

## Project Status

Core document management functionality has been implemented and tested. The final source notebook will be added after group code organisation and review are completed.
