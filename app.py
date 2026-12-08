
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

# DATABASE

if "conn" not in st.session_state:
    conn = sqlite3.connect(":memory:", check_same_thread=False)

    conn.execute("""
        CREATE TABLE tenancy_records (
            DOCUMENT_ID INTEGER PRIMARY KEY,
            DOCUMENT_NAME TEXT,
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

    records = [
        (1, "Tenancy_001.docx", "Alex Example", "Jordan Example",
         "Unit A-01, Sample Residence, Kuala Lumpur",
         "Condominium", "RM1500", "RM4500", "12 months",
         "01/01/2026", "31/12/2026",
         "Alex Example is the owner and Jordan Example is the tenant. "
         "The property is a Condominium located at Unit A-01, "
         "Sample Residence, Kuala Lumpur. The monthly rent is RM1500 "
         "with a deposit of RM4500. The tenancy period is 12 months "
         "from 01/01/2026 to 31/12/2026."),

        (2, "Tenancy_002.docx", "Sam Example", "Taylor Example",
         "Unit B-02, Sample Apartment, Penang",
         "Apartment", "RM1200", "RM3600", "12 months",
         "01/02/2026", "31/01/2027",
         "Sam Example is the owner and Taylor Example is the tenant. "
         "The property is an Apartment located at Unit B-02, "
         "Sample Apartment, Penang. The monthly rent is RM1200 "
         "with a deposit of RM3600. The tenancy period is 12 months "
         "from 01/02/2026 to 31/01/2027."),

        (3, "Tenancy_003.docx", "Morgan Example", "Casey Example",
         "Unit C-03, Sample Heights, Selangor",
         "Service Residence", "RM2200", "RM6600", "24 months",
         "01/03/2026", "28/02/2028",
         "Morgan Example is the owner and Casey Example is the tenant. "
         "The property is a Service Residence located at Unit C-03, "
         "Sample Heights, Selangor. The monthly rent is RM2200 "
         "with a deposit of RM6600. The tenancy period is 24 months "
         "from 01/03/2026 to 28/02/2028.")
    ]

    conn.executemany("""
        INSERT INTO tenancy_records
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, records)

    conn.commit()
    st.session_state.conn = conn

conn = st.session_state.conn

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

st.sidebar.title("🏠 Real Estate DMS")

st.sidebar.caption(
    "Natural Language Processing Project"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Upload Document",
        "Search Documents",
        "Database Management",
        "Document Retrieval",
        "Rental Classification",
        "System Evaluation"
    ]
)

st.sidebar.info(
    "Demonstration mode: fictional tenancy records only. "
    "Changes are temporary."
)

df = load_records()

# DASHBOARD

if page == "Dashboard":

    st.title("Real Estate Document Management System")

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
    col3.metric("Entity Coverage", f"{coverage:.1f}%")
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

elif page == "Upload Document":

    from docx import Document

    st.title("Upload Tenancy Agreement")

    st.info(
        "Public demonstration: upload fictional or "
        "anonymised documents only. Records are temporary."
    )

    st.caption(
        "Automatic extraction using rule-based NLP. "
        "Trained spaCy and Flair models are not connected yet."
    )

    uploaded_file = st.file_uploader(
        "Upload a tenancy agreement",
        type=["docx", "txt"]
    )

    def extract_uploaded_text(file):

        if file.name.lower().endswith(".docx"):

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

        return file.getvalue().decode(
            "utf-8", errors="replace"
        )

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

        st.subheader("Original Document Text")

        with st.expander("View extracted document text"):
            st.text(document_text)

        entities = extract_entities(document_text)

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

    with st.form("edit_record"):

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

    st.info(
        "This demonstration uses illustrative rental thresholds, "
        "not the trained machine learning model."
    )

    rent = st.number_input(
        "Monthly rent (RM)",
        min_value=0,
        value=1500,
        step=100
    )

    if st.button("Classify Rental Tier"):

        if rent < 1000:
            tier = "Low"
        elif rent < 2000:
            tier = "Mid"
        else:
            tier = "High"

        st.metric("Demonstration Rental Tier", tier)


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

    graph_files = sorted([
        path for path in project_folder.rglob("*.png")
        if not any(
            part.startswith(".")
            for part in path.relative_to(project_folder).parts
        )
    ])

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
