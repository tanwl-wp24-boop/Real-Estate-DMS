
import streamlit as st
import pandas as pd
import sqlite3
import re
import html
from difflib import SequenceMatcher

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Real Estate DMS",
    page_icon="🏠",
    layout="wide"
)


# CUSTOM WEBSITE STYLING

st.markdown("""
<style>

    .stApp {
        background-color: #F1F5F9;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    [data-testid="stSidebar"] {
        background-color: #10243E;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #FFFFFF;
    }

    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #0D9488;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
    }

    [data-testid="stMetricValue"] {
        color: #10243E;
        font-weight: 700;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        border-radius: 8px;
        font-weight: 600;
    }

    h1 {
        color: #10243E;
        font-weight: 750;
    }

    h2, h3 {
        color: #1E3A5F;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #E2E8F0;
        border-radius: 10px;
    }

    footer {
        visibility: hidden;
    }

</style>
""", unsafe_allow_html=True)



# TRAINED NLP MODEL LOADERS

from pathlib import Path
from hybrid_ner import hybrid_extract_entities, rule_extract_entities


MODEL_DIR = Path(__file__).resolve().parent / "models"

# Enable spaCy only when its approved model is present.
ENABLE_TRAINED_MODELS = (MODEL_DIR / "spacy_tenancy_ner_v3" / "config.cfg").is_file()
RENTAL_MODEL_DIR = Path(__file__).resolve().parent
ENABLE_RENTAL_MODELS = all(
    (RENTAL_MODEL_DIR / name).is_file()
    for name in ("rental_keyword_model.joblib", "rental_slim_model.joblib")
)

@st.cache_resource
def load_spacy_model():
    import spacy
    return spacy.load(
        MODEL_DIR / "spacy_tenancy_ner_v3"
    )

@st.cache_resource
def load_flair_model():
    import flair
    import torch
    import requests
    from flair.models import SequenceTagger
    from tempfile import TemporaryDirectory

    flair.device = torch.device("cpu")
    url = "https://github.com/tanwl-wp24-boop/Real-Estate-DMS/releases/download/flair-v1/best-model-sf.pt"
    with TemporaryDirectory() as temp:
        path = Path(temp) / "best-model-sf.pt"
        with requests.get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            size = 0
            with path.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    size += len(chunk)
                    if size > 274732391:
                        raise ValueError("Unexpected Flair model size")
                    output.write(chunk)
            if size != 274732391:
                raise ValueError("Incomplete Flair model download")
        model = SequenceTagger.load(str(path))
        model.eval()
        return model



@st.cache_resource
def load_rental_keyword_model():
    import joblib
    return joblib.load(
        RENTAL_MODEL_DIR / "rental_keyword_model.joblib"
    )

@st.cache_resource
def load_rental_slim_model():
    import joblib
    return joblib.load(
        RENTAL_MODEL_DIR / "rental_slim_model.joblib"
    )


# DATABASE - PUBLIC DEMONSTRATION

if "public_db_conn" not in st.session_state:

    demo_conn = sqlite3.connect(
        ":memory:",
        check_same_thread=False
    )

    demo_conn.execute("""
        CREATE TABLE tenancy_records (
            DOCUMENT_ID INTEGER PRIMARY KEY AUTOINCREMENT,
            DOCUMENT_NAME TEXT UNIQUE,
            OWNER_NAME TEXT,
            TENANT_NAME TEXT,
            PROPERTY_ADDRESS TEXT,
            PROPERTY_TYPE TEXT,
            MONTHLY_RENT TEXT,
            DEPOSIT TEXT,
            TENANCY_DURATION TEXT,
            TENANCY_START TEXT,
            TENANCY_END TEXT,
            DOCUMENT_TEXT TEXT
        )
    """)

    demo_records = [
        (
            "Demo_Agreement_001.docx",
            "Alex Example",
            "Jordan Example",
            "Unit A-01, Sample Residence",
            "Residential",
            "RM1500",
            "RM4500",
            "12 months",
            "01/01/2026",
            "31/12/2026"
        ),
        (
            "Demo_Agreement_002.docx",
            "Taylor Example",
            "Morgan Example",
            "Unit B-02, Sample Business Centre",
            "Commercial",
            "RM3500",
            "RM10500",
            "24 months",
            "01/01/2026",
            "31/12/2027"
        ),
        (
            "Demo_Agreement_003.docx",
            "Casey Example",
            "Jamie Example",
            "Unit C-03, Sample Apartment",
            "Residential",
            "RM2200",
            "RM6600",
            "12 months",
            "01/03/2026",
            "28/02/2027"
        )
    ]

    for record in demo_records:

        document_text = f"""
        TENANCY AGREEMENT

        Owner: {record[1]}
        Tenant: {record[2]}
        Property Address: {record[3]}
        Property Type: {record[4]}
        Monthly Rent: {record[5]}
        Security Deposit: {record[6]}
        Tenancy Duration: {record[7]}
        Tenancy Start: {record[8]}
        Tenancy End: {record[9]}

        This is a fictional tenancy agreement
        created for academic demonstration purposes.
        """

        demo_conn.execute("""
            INSERT INTO tenancy_records (
                DOCUMENT_NAME,
                OWNER_NAME,
                TENANT_NAME,
                PROPERTY_ADDRESS,
                PROPERTY_TYPE,
                MONTHLY_RENT,
                DEPOSIT,
                TENANCY_DURATION,
                TENANCY_START,
                TENANCY_END,
                DOCUMENT_TEXT
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (*record, document_text))


    # Load additional public demonstration records

    import json

    demo_json_path = (
        Path(__file__).resolve().parent / "demo_records.json"
    )

    if demo_json_path.is_file():

        with open(demo_json_path, "r", encoding="utf-8") as f:
            additional_records = json.load(f)

        for record in additional_records:

            demo_conn.execute("""
                INSERT OR IGNORE INTO tenancy_records (
                    DOCUMENT_NAME,
                    OWNER_NAME,
                    TENANT_NAME,
                    PROPERTY_ADDRESS,
                    PROPERTY_TYPE,
                    MONTHLY_RENT,
                    DEPOSIT,
                    TENANCY_DURATION,
                    TENANCY_START,
                    TENANCY_END,
                    DOCUMENT_TEXT
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record["DOCUMENT_NAME"],
                record.get("OWNER_NAME"),
                record.get("TENANT_NAME"),
                record.get("PROPERTY_ADDRESS"),
                record.get("PROPERTY_TYPE"),
                record.get("MONTHLY_RENT"),
                record.get("DEPOSIT"),
                record.get("TENANCY_DURATION"),
                record.get("TENANCY_START"),
                record.get("TENANCY_END"),
                record.get("DOCUMENT_TEXT")
            ))

    demo_conn.commit()

    st.session_state.public_db_conn = demo_conn

conn = st.session_state.public_db_conn



ENTITY_LABELS = [
    "OWNER_NAME",
    "TENANT_NAME",
    "PROPERTY_ADDRESS",
    "PROPERTY_TYPE",
    "MONTHLY_RENT",
    "DEPOSIT",
    "TENANCY_DURATION",
    "TENANCY_START",
    "TENANCY_END"
]

def load_records():
    return pd.read_sql_query(
        "SELECT * FROM tenancy_records", conn
    )

# EXACT AND SIMILAR SEARCH

def normalize_search_text(value):
    return " ".join(str(value).lower().split())

def search_records(feature, keyword, threshold=0.6):
    data = load_records()

    keyword = normalize_search_text(keyword)

    values = data[feature].fillna("").apply(
        normalize_search_text
    )

    exact = data[values == keyword].copy()

    if not exact.empty:
        exact["MATCH_TYPE"] = "Exact"
        exact["SIMILARITY"] = 1.0
        return exact

    data["SIMILARITY"] = values.apply(
        lambda value: SequenceMatcher(
            None, keyword, value
        ).ratio()
    )

    results = data[
        data["SIMILARITY"] >= threshold
    ].copy()

    results["MATCH_TYPE"] = "Similar"

    return results.sort_values(
        "SIMILARITY", ascending=False
    )

# ENTITY HIGHLIGHTING

def highlight_document(text, entities):

    colors = [
        "#FDE68A", "#BFDBFE", "#BBF7D0",
        "#FBCFE8", "#DDD6FE", "#FED7AA",
        "#A5F3FC", "#FECACA", "#D9F99D"
    ]

    matches = []

    for label, color in zip(ENTITY_LABELS, colors):

        value = entities.get(label)

        if pd.isna(value) or not str(value).strip():
            continue

        for match in re.finditer(
            re.escape(str(value)), text, re.IGNORECASE
        ):
            matches.append(
                (match.start(), match.end(), label, color)
            )

    matches.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    output = ""
    position = 0

    for start, end, label, color in matches:

        if start < position:
            continue

        output += html.escape(text[position:start])

        output += (
            f'<mark style="background:{color};'
            f'color:#111;padding:4px;border-radius:4px;">'
            f'{html.escape(text[start:end])}'
            f' <small><b>{label}</b></small></mark>'
        )

        position = end

    output += html.escape(text[position:])

    return output


# SIDEBAR

with st.sidebar:

    st.markdown("""
        <div style="padding: 12px 0;">
            <h2 style="color: white; margin-bottom: 0;">
                🏢 RealEstate DMS
            </h2>
            <p style="color: #CBD5E1; font-size: 13px;">
                Intelligent Document Management
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### WORKSPACE")

    navigation = {
        "📊 Dashboard": "Dashboard",
        "📤 Upload Document": "Upload Document",
        "🔍 Search Documents": "Search Documents",
        "🗃️ Database Management": "Database Management",
        "📄 Document Retrieval": "Document Retrieval",
        "🏘️ Rental Classification": "Rental Classification",
        "📈 System Evaluation": "System Evaluation"
    }

    selected_page = st.radio(
        "Navigation",
        list(navigation.keys()),
        label_visibility="collapsed"
    )

    page = navigation[selected_page]

    st.divider()

    st.markdown("### SYSTEM STATUS")

    st.success("Demo database connected")
    st.info(
        "Public demonstration mode. All initial records "
        "are fictional. Changes are temporary."
    )

    st.caption("spaCy V3 and Hybrid NER: model files available" if ENABLE_TRAINED_MODELS else "spaCy V3 unavailable; validated rules available.")
    st.caption("Flair NER: experimental on-demand loading.")
    st.caption("Rental models: files available" if ENABLE_RENTAL_MODELS else "Rental models: unavailable")

    st.divider()

    st.caption("BMDS2123 | Natural Language Processing")
    st.caption("Real Estate DMS © 2026")



df = load_records()

# DASHBOARD

if page == "Dashboard":

    
    st.markdown("""
        <div style="
            background: linear-gradient(110deg, #10243E, #1E5268);
            padding: 32px;
            border-radius: 15px;
            margin-bottom: 25px;
        ">
            <p style="
                color: #5EEAD4;
                font-size: 13px;
                letter-spacing: 2px;
                margin: 0;
            ">
                INTELLIGENT PROPERTY MANAGEMENT
            </p>
            <h1 style="color: white; margin: 8px 0;">
                Real Estate Document Management System
            </h1>
            <p style="color: #CBD5E1; margin: 0;">
                Extract, manage, search and analyse tenancy
                agreements using Natural Language Processing.
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.subheader("📊 System Overview")
    st.caption("Monitor document records and entity extraction coverage.")


    st.write(
        "An NLP-based system for managing, searching "
        "and retrieving tenancy agreement information."
    )

    col1, col2, col3, col4 = st.columns(4)

    populated = sum(
        (
            df[label].notna()
            & df[label].fillna("").astype(str).str.strip().ne("")
        ).sum()
        for label in ENTITY_LABELS
    )

    total_fields = len(df) * len(ENTITY_LABELS)

    coverage = (
        populated / total_fields * 100
        if total_fields else 0
    )

    col1.metric("Documents", len(df))
    col2.metric("Entity Categories", len(ENTITY_LABELS))
    col3.metric("Demo Field Coverage", f"{coverage:.1f}%")
    col4.metric("Database", "Connected")

    st.subheader("Document Overview")

    st.dataframe(
        df.drop(columns=["DOCUMENT_TEXT"]),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Property Types")

    st.bar_chart(
        df["PROPERTY_TYPE"].value_counts()
    )


# DOCUMENT UPLOAD AND ENTITY EXTRACTION


    st.divider()

    st.subheader("System Capabilities")

    feature1, feature2, feature3 = st.columns(3)

    with feature1:
        with st.container(border=True):
            st.markdown("### 🧠 Intelligent Extraction")
            st.write(
                "Extract nine tenancy entity categories "
                "using spaCy V3, Hybrid NER, Flair and validated rules."
                if ENABLE_TRAINED_MODELS else "Extract entities using validated rules."
            )

    with feature2:
        with st.container(border=True):
            st.markdown("### 🔍 Smart Document Search")
            st.write(
                "Retrieve tenancy agreements using "
                "exact and similarity-based matching."
            )

    with feature3:
        with st.container(border=True):
            st.markdown("### 🏘️ Rental Classification")
            st.write(
                "Predict rental tiers using trained keyword and slim models."
                if ENABLE_RENTAL_MODELS else "Trained rental models are not currently available online."
            )

    st.divider()

    st.caption(
        "BMDS2123 Natural Language Processing | "
        "Real Estate Document Management System"
    )



elif page == "Upload Document":

    from docx import Document

    st.title("Upload Tenancy Agreement")

    st.info(
        "Please upload fictional or anonymised documents only. "
        "Uploaded records are stored temporarily in your session."
    )

    st.caption(
        "Choose spaCy V3, Hybrid NER, Flair or validated rules."
        if ENABLE_TRAINED_MODELS else "Validated rules available; trained NER unavailable."
    )

    uploaded_file = st.file_uploader(
        "Upload a tenancy agreement",
        type=["docx", "txt", "jpg", "jpeg", "png", "pdf"]
    )


    @st.cache_resource
    def load_ocr_model():
        import easyocr

        return easyocr.Reader(
            ["en", "ms"],
            gpu=False
        )

    def extract_image_text(file):
        import numpy as np
        from PIL import Image, ImageOps

        image = Image.open(file)
        image = ImageOps.exif_transpose(image)
        image.thumbnail((1600, 1600))
        image = image.convert("RGB")

        reader = load_ocr_model()

        results = reader.readtext(
            np.array(image),
            detail=0,
            paragraph=False
        )

        return "\n".join(results)




    @st.cache_resource
    def load_ocr_model():
        import easyocr

        return easyocr.Reader(
            ["en", "ms"],
            gpu=False
        )

    def extract_uploaded_text(file):

        filename = file.name.lower()

        # Image extraction using OCR
        if filename.endswith((".jpg", ".jpeg", ".png")):

            import numpy as np
            import hashlib
            from PIL import Image, ImageOps
            from io import BytesIO

            image_key = hashlib.sha256(
                file.getvalue()
            ).hexdigest()

            if st.session_state.get("ocr_image_key") != image_key:

                with st.spinner("Reading image using OCR..."):

                    image = Image.open(BytesIO(file.getvalue()))
                    image = ImageOps.exif_transpose(image)
                    image.thumbnail((1600, 1600))
                    image = image.convert("RGB")

                    reader = load_ocr_model()

                    results = reader.readtext(
                        np.array(image),
                        detail=0,
                        paragraph=False
                    )

                    text = "\n".join(results)

                st.session_state["ocr_text"] = text
                st.session_state["ocr_image_key"] = image_key

            return st.session_state["ocr_text"]


        # PDF document extraction
        elif filename.endswith(".pdf"):

            import pymupdf
            import numpy as np
            import hashlib

            pdf_key = hashlib.sha256(
                file.getvalue()
            ).hexdigest()

            if st.session_state.get("pdf_key") != pdf_key:

                parts = []

                with st.spinner("Extracting PDF text..."):

                    with pymupdf.open(
                        stream=file.getvalue(),
                        filetype="pdf"
                    ) as pdf:

                        if len(pdf) > 10:
                            raise ValueError(
                                "Maximum 10 PDF pages allowed."
                            )

                        if pdf.needs_pass:
                            raise ValueError(
                                "Password-protected PDF is not supported."
                            )

                        for page in pdf:

                            text = page.get_text(sort=True)

                            # OCR for scanned pages
                            if len(text.strip()) < 30:

                                scale = min(
                                    2.0,
                                    1800 / max(
                                        page.rect.width,
                                        page.rect.height
                                    )
                                )

                                pix = page.get_pixmap(
                                    matrix=pymupdf.Matrix(scale, scale),
                                    colorspace=pymupdf.csRGB,
                                    alpha=False
                                )

                                image = np.frombuffer(
                                    pix.samples,
                                    dtype=np.uint8
                                ).reshape(
                                    pix.height,
                                    pix.width,
                                    3
                                )

                                reader = load_ocr_model()

                                results = reader.readtext(
                                    image,
                                    detail=0,
                                    paragraph=False
                                )

                                if results:
                                    text = "\n".join(results)

                            parts.append(text)

                st.session_state["pdf_text"] = "\n".join(parts)
                st.session_state["pdf_key"] = pdf_key

            return st.session_state["pdf_text"]

        # Word document extraction
        elif filename.endswith(".docx"):

            document = Document(file)
            parts = []

            for paragraph in document.paragraphs:
                if paragraph.text.strip():
                    parts.append(paragraph.text)

            for table in document.tables:
                for row in table.rows:
                    parts.append(
                        " | ".join(
                            cell.text for cell in row.cells
                        )
                    )

            return "\n".join(parts)

        # Text file extraction
        elif filename.endswith(".txt"):

            return file.getvalue().decode(
                "utf-8", errors="replace"
            )

        else:
            raise ValueError("Unsupported file format.")
    def extract_entities(text):

        patterns = {
            "OWNER_NAME": [
                r"(?:owner|landlord)\s*[:\-]?\s*([A-Za-z][A-Za-z .@'-]+?)(?=\s+(?:agrees|has|shall|is|and)\b|[,;\n]|$)",
                r"([A-Za-z][A-Za-z .@'-]+?)\s+is the owner"
            ],

            "TENANT_NAME": [
                r"tenant\s*[:\-]?\s*([A-Za-z][A-Za-z .@'-]+?)(?=\s+(?:agrees|has|shall|is|and)\b|[,;\n]|$)",
                r"([A-Za-z][A-Za-z .@'-]+?)\s+is the tenant"
            ],

            "PROPERTY_ADDRESS": [
                r"(?:property address|address|located at)\s*[:\-]?\s*([^\n;]+?)(?=\.\s|\n|$)"
            ],

            "PROPERTY_TYPE": [
                r"\b(service residence|condominium|apartment|terrace house|bungalow|semi-detached|flat|studio)\b"
            ],

            "MONTHLY_RENT": [
                r"(?:monthly rent|rental per month|monthly rental)\s*(?:is|of|:)?\s*(RM\s*[\d,]+(?:\.\d{2})?)",
                r"(RM\s*[\d,]+(?:\.\d{2})?)\s*(?:per month|monthly)"
            ],

            "DEPOSIT": [
                r"(?:security deposit|deposit)\s*(?:is|of|:)?\s*(RM\s*[\d,]+(?:\.\d{2})?)"
            ],

            "TENANCY_DURATION": [
                r"(\d+\s*(?:months?|years?))"
            ],

            "TENANCY_START": [
                r"(?:starting from|commencing on|start date|from)\s*[:\-]?\s*(\d{1,2}[./-]\d{1,2}[./-]\d{4})",
                r"(?:starting from|commencing on|start date|from)\s*[:\-]?\s*(\d{1,2}\s+[A-Za-z]+\s+\d{4})"
            ],

            "TENANCY_END": [
                r"(?:ending on|expiry date|end date|until|to)\s*[:\-]?\s*(\d{1,2}[./-]\d{1,2}[./-]\d{4})",
                r"(?:ending on|expiry date|end date|until|to)\s*[:\-]?\s*(\d{1,2}\s+[A-Za-z]+\s+\d{4})"
            ]
        }

        entities = {}

        for label in ENTITY_LABELS:

            entities[label] = None

            for pattern in patterns.get(label, []):

                match = re.search(
                    pattern,
                    text,
                    re.IGNORECASE
                )

                if match:
                    entities[label] = match.group(1).strip()
                    break

        return entities

    if uploaded_file is not None:

        if uploaded_file.size > 2 * 1024 * 1024:
            st.warning("Please upload a file of 2 MB or less.")
            st.stop()
        try:
            document_text = extract_uploaded_text(
                uploaded_file
            )

        except Exception:
            st.error("Unable to read the uploaded document.")
            st.stop()

        if not document_text.strip():
            st.warning("No readable text found.")
            st.stop()

        if len(document_text) > 50000:
            st.warning("Please use a document of 50,000 characters or less.")
            st.stop()

        st.subheader("Original Document Text")

        with st.expander("View extracted document text"):
            st.text(document_text)

        
        extraction_method = st.selectbox(
            "Select NLP Extraction Model",
            [
                "Hybrid (spaCy V3 + Rules)",
                "spaCy V3",
                "Rule-Based (Validated)", "Flair"
            ] if ENABLE_TRAINED_MODELS else ["Rule-Based (Validated)", "Flair"]
        )

        entities = {
            label: None for label in ENTITY_LABELS
        }

        try:

            if extraction_method == "Hybrid (spaCy V3 + Rules)":
                entities = hybrid_extract_entities(document_text, load_spacy_model())
            elif extraction_method == "spaCy V3":
                doc = load_spacy_model()(document_text)
                for ent in doc.ents:
                    if ent.label_ in entities and not entities[ent.label_]:
                        entities[ent.label_] = ent.text
            elif extraction_method == "Flair":
                if len(document_text) > 5000:
                    st.warning("For the experimental cloud Flair model, use a sample of at most 5,000 characters.")
                    st.stop()
                from flair.data import Sentence
                with st.spinner("Loading Flair and extracting entities..."):
                    tagger = load_flair_model()
                    sentence = Sentence(document_text)
                    tagger.predict(sentence)
                mapping = {"PROPERTY": "PROPERTY_ADDRESS", "PROPERTY_T": "PROPERTY_TYPE",
                           "MONTHLY": "MONTHLY_RENT", "TENANCY": "TENANCY_DURATION",
                           "TENANCY_S": "TENANCY_START", "TENANCY_E": "TENANCY_END"}
                for span in sentence.get_spans("ner"):
                    original = span.get_label("ner").value
                    label = mapping.get(original, original)
                    if label in entities and not entities[label]:
                        entities[label] = span.text
            else:
                entities = rule_extract_entities(document_text)
        except Exception:
            import logging
            logging.exception("Entity extraction failed")
            st.error("Extraction failed. Try Rule-Based (Validated) or check the deployment logs.")
            st.stop()

        detected = sum(
            bool(value)
            for value in entities.values()
        )

        st.metric(
            "Entity Categories Detected",
            f"{detected}/9"
        )

        st.subheader("Review and Correct Extracted Entities")

        with st.form("upload_review_form"):

            corrected = {}

            for label in ENTITY_LABELS:

                corrected[label] = st.text_input(
                    label.replace("_", " ").title(),
                    value=entities[label] or ""
                )

            submitted = st.form_submit_button(
                "Save to Database"
            )

            if submitted:

                existing = conn.execute(
                    "SELECT DOCUMENT_ID "
                    "FROM tenancy_records "
                    "WHERE DOCUMENT_NAME = ?",
                    (uploaded_file.name,)
                ).fetchone()

                if existing:

                    st.warning(
                        "This document already exists."
                    )

                else:

                    columns = ", ".join(ENTITY_LABELS)

                    placeholders = ", ".join(
                        ["?"] * len(ENTITY_LABELS)
                    )

                    values = [
                        corrected[label].strip() or None
                        for label in ENTITY_LABELS
                    ]

                    conn.execute(
                        f"INSERT INTO tenancy_records "
                        f"(DOCUMENT_NAME, {columns}, DOCUMENT_TEXT) "
                        f"VALUES (?, {placeholders}, ?)",
                        [uploaded_file.name]
                        + values
                        + [document_text]
                    )

                    conn.commit()

                    st.success(
                        "Document successfully saved "
                        "to the session database!"
                    )

        st.subheader("Automatic Entity Highlighting")

        st.markdown(
            '<div style="line-height:2.8;">'
            + highlight_document(
                document_text, entities
            )
            + '</div>',
            unsafe_allow_html=True
        )


# SEARCH DOCUMENTS

elif page == "Search Documents":

    st.title("Search Tenancy Documents")

    feature = st.selectbox(
        "Search by entity",
        ENTITY_LABELS
    )

    keyword = st.text_input(
        "Enter search keyword"
    )

    threshold = st.slider(
        "Similarity threshold",
        0.0, 1.0, 0.6, 0.05
    )

    if st.button("Search", type="primary"):

        if not keyword.strip():
            st.warning("Please enter a keyword.")

        else:
            results = search_records(
                feature, keyword, threshold
            )

            if results.empty:
                st.warning("No matching documents found.")

            else:
                st.success(
                    f"{len(results)} matching documents found."
                )

                st.dataframe(
                    results.drop(columns=["DOCUMENT_TEXT"]),
                    use_container_width=True,
                    hide_index=True
                )

# DATABASE MANAGEMENT

elif page == "Database Management":

    st.title("Database Management")

    st.dataframe(
        df.drop(columns=["DOCUMENT_TEXT"]),
        use_container_width=True,
        hide_index=True
    )

    selected_id = st.selectbox(
        "Select document ID",
        df["DOCUMENT_ID"].tolist()
    )

    record = df[
        df["DOCUMENT_ID"] == selected_id
    ].iloc[0]

    with st.form(f"edit_record_{selected_id}"):

        st.subheader("Edit Tenancy Information")

        updated = {}

        for label in ENTITY_LABELS:
            updated[label] = st.text_input(
                label.replace("_", " ").title(),
                value=str(record[label])
                if pd.notna(record[label]) else ""
            )

        if st.form_submit_button("Save Changes"):

            assignments = ", ".join(
                f"{label} = ?" for label in ENTITY_LABELS
            )

            values = [
                updated[label].strip() or None
                for label in ENTITY_LABELS
            ]

            conn.execute(
                f"UPDATE tenancy_records SET {assignments} "
                "WHERE DOCUMENT_ID = ?",
                values + [int(selected_id)]
            )

            conn.commit()

            st.success("Record updated for this session.")
            st.rerun()

# DOCUMENT RETRIEVAL

elif page == "Document Retrieval":

    st.title("Document Retrieval and Entity Highlighting")

    selected = st.selectbox(
        "Select document",
        df["DOCUMENT_NAME"].tolist()
    )

    record = df[
        df["DOCUMENT_NAME"] == selected
    ].iloc[0]

    entities = {
        label: record[label]
        for label in ENTITY_LABELS
    }

    st.subheader("Extracted Entities")

    st.dataframe(
        pd.DataFrame({
            "Entity": list(entities.keys()),
            "Value": list(entities.values())
        }),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Highlighted Document")

    highlighted = highlight_document(
        record["DOCUMENT_TEXT"], entities
    )

    st.markdown(
        f'<div style="line-height:2.8;">'
        f'{highlighted}</div>',
        unsafe_allow_html=True
    )


# RENTAL CLASSIFICATION

elif page == "Rental Classification":

    st.title("Rental Tier Classification")

    if not ENABLE_RENTAL_MODELS:
        st.info("The rental model files are unavailable in this deployment.")
        st.markdown("**Keyword model:** TF-IDF and Logistic Regression using property name, area, type, furnishing and facilities.")
        st.markdown("**Slim model:** TF-IDF and Logistic Regression using city, area and facilities.")
        st.stop()

    st.caption(
        "Rental tier prediction using trained TF-IDF "
        "and Logistic Regression models."
    )

    rental_method = st.selectbox(
        "Select Classification Model",
        [
            "Keyword Model",
            "Slim Model"
        ]
    )

    st.subheader("Property Information")

    def clean(value):
        return str(value).strip().lower().replace(" ", "_")

    if rental_method == "Keyword Model":

        property_name = st.text_input(
            "Property Name"
        )

        location = st.text_input(
            "Location / Area",
            placeholder="Kuala Lumpur - Cheras"
        )

        property_type = st.selectbox(
            "Property Type",
            [
                "Apartment",
                "Condominium",
                "Service Residence",
                "Flat",
                "Others"
            ]
        )

        furnished = st.selectbox(
            "Furnishing",
            [
                "Fully Furnished",
                "Partially Furnished",
                "Not Furnished"
            ]
        )

    else:

        city = st.text_input(
            "City",
            placeholder="Kuala Lumpur"
        )

        area = st.text_input(
            "Area",
            placeholder="Cheras"
        )

    facilities = st.multiselect(
        "Property Facilities",
        [
            "Parking",
            "Security",
            "Lift",
            "Swimming Pool",
            "Gymnasium",
            "Playground",
            "Multipurpose Hall",
            "Sauna",
            "Barbeque Area",
            "Jogging Track",
            "Mini Market",
            "Near KTM/LRT"
        ]
    )

    additional = st.text_input(
        "Additional Facilities (comma-separated)",
        placeholder="Washing Machine, Cooking Allowed"
    )

    if st.button("Predict Rental Tier", type="primary"):

        try:

            words = [
                clean(item)
                for item in facilities
            ]

            words += [
                clean(item)
                for item in additional.split(",")
                if item.strip() and not item.strip().isdigit()
            ]

            if rental_method == "Keyword Model":

                words.append(
                    "area_" + clean(
                        location.split(" - ")[-1]
                    )
                )

                words.append(
                    "furnish_" + clean(furnished)
                )

                words.append(
                    "type_" + clean(property_type)
                )

                skip = ["the", "and", "sdn", "bhd"]

                words += [
                    "name_" + word
                    for word in property_name.lower().split()
                    if word.isalpha()
                    and len(word) > 2
                    and word not in skip
                ]

                rental_model = load_rental_keyword_model()

            else:

                words = list(dict.fromkeys(words))

                if area.strip():
                    words.append("area_" + clean(area))

                if city.strip():
                    words.append("city_" + clean(city))

                rental_model = load_rental_slim_model()

            input_text = " ".join(words)

            if not input_text.strip():

                st.warning(
                    "Please enter property information."
                )
                st.stop()

            vectorizer = rental_model.steps[0][1]

            if vectorizer.transform([input_text]).nnz == 0:

                st.warning(
                    "None of the entered features are "
                    "recognised by the trained model."
                )
                st.stop()

            prediction = rental_model.predict(
                [input_text]
            )[0]

            probabilities = rental_model.predict_proba(
                [input_text]
            )[0]

            classes = rental_model.classes_

            st.divider()

            st.subheader("Classification Result")

            st.metric(
                "Predicted Rental Tier",
                prediction
            )

            probability_df = pd.DataFrame({
                "Rental Tier": classes,
                "Model Probability (%)": probabilities * 100
            })

            st.bar_chart(
                probability_df.set_index("Rental Tier")
            )

            st.dataframe(
                probability_df.round(2),
                hide_index=True,
                use_container_width=True
            )

            with st.expander("View Processed NLP Features"):
                st.code(input_text)

            st.info(
                "The prediction is based on learned "
                "property characteristics, not a fixed "
                "monthly rental threshold."
            )

        except Exception as error:

            st.error(
                f"Rental classification failed: {error}"
            )

# SYSTEM EVALUATION

elif page == "System Evaluation":

    from pathlib import Path

    st.title("System Evaluation")

    st.write(
        "Evaluation results from the Real Estate DMS "
        "model training and system testing."
    )

    st.subheader("Actual Project Evaluation Results")

    st.caption(
        "These results were generated during the original "
        "Google Colab experiments, not from the fictional "
        "Streamlit demonstration database."
    )

    project_folder = Path(__file__).resolve().parent

    approved_graphs = [
        "ner_comparison.png", "ner_training_loss.png",
        "spacy_v3_comparison.png", "spacy_v3_entity_scores.png",
        "spacy_v3_training_loss.png", "spacy_v3_validation_scores.png",
        "final_entity_coverage.png", "search_response_time.png",
        "functional_testing_results.png"
    ]
    graph_files = [project_folder / name for name in approved_graphs
                   if (project_folder / name).is_file()]

    if graph_files:

        for graph in graph_files:

            graph_title = (
                graph.stem
                .replace("_", " ")
                .replace("-", " ")
                .title()
            )

            st.subheader(graph_title)

            st.image(
                str(graph),
                use_container_width=True
            )

            st.divider()

    else:

        st.warning("No evaluation graphs found in the repository.")

    st.subheader("Current Demonstration Database Coverage")

    coverage = []

    for label in ENTITY_LABELS:

        populated = (
            df[label].notna()
            & df[label].fillna("").astype(str).str.strip().ne("")
        ).sum()

        coverage.append({
            "Entity": label,
            "Coverage (%)": (
                populated / len(df) * 100
                if len(df) else 0
            )
        })

    coverage_df = pd.DataFrame(coverage)

    st.bar_chart(
        coverage_df.set_index("Entity")
    )

    st.dataframe(
        coverage_df,
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Entity coverage measures populated fields, "
        "not extraction accuracy."
    )
