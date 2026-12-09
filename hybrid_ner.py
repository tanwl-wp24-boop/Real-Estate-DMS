
import re
from dateutil.parser import parse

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


# SPACY V3 ENTITY EXTRACTION

def extract_tenancy_entities(text, nlp):

    extracted = {
        label: None for label in ENTITY_LABELS
    }

    if not isinstance(text, str) or not text.strip():
        return extracted

    doc = nlp(text)

    for ent in doc.ents:

        if ent.label_ in extracted:

            if extracted[ent.label_] is None:
                extracted[ent.label_] = ent.text.strip()

    return extracted


# RENT AND DEPOSIT EXTRACTION

def extract_financial_entities(text):

    currency = r"(?:RM|MYR|Rs\.?|INR|₹)\s*\d[\d,]*(?:\.\d{1,2})?"

    rent_patterns = [
        rf"(?:monthly rent|monthly rental|rent per month)"
        rf"\s*(?:of|is|shall be|:)?\s*({currency})",

        rf"({currency})\s*(?:per month|monthly)"
    ]

    deposit_patterns = [
        rf"(?:security deposit|deposit|advance amount)"
        rf"\s*(?:of|is|shall be|:)?\s*({currency})",

        rf"({currency})\s*(?:\([^)]*\))?"
        r"\s*as\s+(?:an?\s+)?"
        r"(?:advance amount|security deposit|deposit)"
    ]

    def find_amount(patterns):

        for pattern in patterns:

            match = re.search(
                pattern, text, re.IGNORECASE
            )

            if match:
                return match.group(1).strip()

        return None

    return {
        "MONTHLY_RENT": find_amount(rent_patterns),
        "DEPOSIT": find_amount(deposit_patterns)
    }


# OWNER AND TENANT EXTRACTION

def extract_person_entities(text):

    owner_patterns = [
        r"(?:landlord|owner)\s*(?:name)?\s*:\s*([^,\n()]+)",

        r"\bbetween\s+([^,\n()]+),",

        r"\b([A-Z][A-Za-z. ]{1,60}),\s*the landlord\b",

        r"\b([A-Z][A-Za-z. ]{1,60}),\s*the owner\b"
    ]

    tenant_patterns = [
        r"(?:tenant)\s*(?:name)?\s*:\s*([^,\n()]+)",

        r"\)\s*of the house and\s+([^,\n()]+),",

        r"\b([A-Z][A-Za-z. ]{1,60}),\s*the tenant\b",

        r"\band\s+([^,\n()]+),[^.]{0,300}"
        r"\(hereinafter referred to as tenant\)",

        r"\band\s+([^,\n()]+),\s*hereinafter referred to as the tenant"
    ]

    def find_name(patterns):

        for pattern in patterns:

            match = re.search(
                pattern, text, re.IGNORECASE
            )

            if match:
                return match.group(1).strip()

        return None

    return {
        "OWNER_NAME": find_name(owner_patterns),
        "TENANT_NAME": find_name(tenant_patterns)
    }


# PROPERTY ADDRESS AND TYPE

def extract_property_entities(text):

    property_address = None
    property_type = None

    address_patterns = [
        r"take on rent\s+(.*?)\s+along with",

        r"(?:rented premises|leased premises|property)"
        r"\s+(?:are|is)\s+located at\s+([^\n]+)",

        r"(?:property address|premises address)"
        r"\s*:\s*([^\n]+)",

        r"premises situated at\s+(.*?)(?:\n|;|\(hereinafter)",

        r"located at\s+(.+?)(?:,\s*to the tenant|[;\n]|\.\s|$)"
    ]

    for pattern in address_patterns:

        match = re.search(
            pattern, text,
            re.IGNORECASE | re.DOTALL
        )

        if match:
            property_address = match.group(1).strip()
            break

    commercial_pattern = (
        r"\b(commercial|business purposes|office premises|"
        r"shoplot|retail premises|commercial purposes)\b"
    )

    residential_pattern = (
        r"\b(residential|house rental|dwelling|"
        r"residential purposes|apartment|condominium|"
        r"terrace house|bungalow|service residence|flat|studio)\b"
    )

    commercial_match = re.search(
        commercial_pattern, text, re.IGNORECASE
    )

    residential_match = re.search(
        residential_pattern, text, re.IGNORECASE
    )

    if commercial_match and not residential_match:
        property_type = "Commercial"

    elif residential_match and not commercial_match:
        property_type = "Residential"

    return {
        "PROPERTY_ADDRESS": property_address,
        "PROPERTY_TYPE": property_type
    }


# TENANCY DURATION AND DATES

def extract_tenancy_dates(text):

    month = (
        r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|"
        r"Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
        r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|"
        r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    )

    date_pattern = (
        rf"(?:{month}\s+\d{{1,2}},?\s+\d{{4}}"
        rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+"
        rf"(?:day\s+of\s+)?{month}\s+\d{{4}}"
        r"|\d{1,2}[./-]\d{1,2}[./-]\d{4})"
    )

    duration_patterns = [
        r"(?:period of this agreement shall be|"
        r"period of|tenancy period is|tenancy duration|"
        r"tenancy period shall be)"
        r"\s*:?\s*"
        r"((?:\d+|one|two|three|four|five|six|seven|"
        r"eight|nine|ten|eleven|twelve|twenty[- ]four)"
        r"\s+(?:months?|years?))"
    ]

    start_patterns = [
        rf"(?:commencing|commence|starting|effective)"
        rf"\s+(?:from|on)?\s*({date_pattern})",

        rf"w\.?\s*e\.?\s*f\.?\s*({date_pattern})",

        rf"\bfrom\s+({date_pattern})",

        rf"(?:tenancy start date|commencement date|start date)"
        rf"\s*:\s*({date_pattern})"
    ]

    end_patterns = [
        rf"(?:ending|expiring|expire|ends|expires)"
        rf"\s+(?:on)?\s*({date_pattern})",

        rf"\b(?:until|up to|to)\s+({date_pattern})",

        rf"(?:tenancy end date|expiry date|expiration date|end date)"
        rf"\s*:\s*({date_pattern})"
    ]

    def find_value(patterns):

        for pattern in patterns:

            match = re.search(
                pattern, text, re.IGNORECASE
            )

            if match:
                return match.group(1).strip()

        return None

    return {
        "TENANCY_DURATION": find_value(duration_patterns),
        "TENANCY_START": find_value(start_patterns),
        "TENANCY_END": find_value(end_patterns)
    }


# ENTITY VALIDATION

def validate_entity(label, value):

    if value is None:
        return None

    value = str(value).strip()

    if not value:
        return None

    if label in ["OWNER_NAME", "TENANT_NAME"]:

        invalid_words = (
            r"\b(months?|years?|yrs?|residential|commercial|"
            r"whereas|stamp duty|if any|provided|"
            r"agreement|premises|landlord|tenant|"
            r"january|february|march|april|may|june|"
            r"july|august|september|october|"
            r"november|december|aged|termination)\b"
        )

        if re.search(invalid_words, value, re.IGNORECASE):
            return None

        if re.search(r"\d", value):
            return None

        if len(value) < 2 or len(value.split()) > 8:
            return None

        if not re.search(r"[A-Za-z]", value):
            return None

        if value.lower().strip(".") in ["mr", "mrs", "ms", "dr"]:
            return None

    elif label in ["MONTHLY_RENT", "DEPOSIT"]:

        money_pattern = (
            r"(?:RM|MYR|Rs\.?|INR|USD|SGD|₹|\$)"
            r"\s*\d[\d,]*(?:\.\d+)?(?:/-)?"
        )

        if not re.fullmatch(
            money_pattern, value, re.IGNORECASE
        ):
            return None

    elif label == "TENANCY_DURATION":

        duration_pattern = (
            r"(?:\d+|one|two|three|four|five|six|"
            r"seven|eight|nine|ten|eleven|twelve|"
            r"twenty[- ]four)\s+(?:months?|years?)"
        )

        if not re.fullmatch(
            duration_pattern, value, re.IGNORECASE
        ):
            return None

    elif label in ["TENANCY_START", "TENANCY_END"]:

        if not re.search(r"\b\d{4}\b", value):
            return None

        if len(re.findall(r"\d+", value)) < 2:
            return None

        try:

            cleaned_date = re.sub(
                r"\bday of\b", "", value,
                flags=re.IGNORECASE
            )

            parse(cleaned_date, fuzzy=False)

        except (ValueError, OverflowError):
            return None

    elif label == "PROPERTY_TYPE":

        if value.lower() not in [
            "residential", "commercial"
        ]:
            return None

        value = value.title()

    return value


# FINAL HYBRID EXTRACTION

def hybrid_extract_entities(text, nlp):

    if not isinstance(text, str) or not text.strip():

        return {
            label: None for label in ENTITY_LABELS
        }

    extracted = extract_tenancy_entities(text, nlp)

    rule_results = {}

    rule_results.update(extract_financial_entities(text))
    rule_results.update(extract_person_entities(text))
    rule_results.update(extract_property_entities(text))
    rule_results.update(extract_tenancy_dates(text))

    for label, value in rule_results.items():

        validated_value = validate_entity(label, value)

        if validated_value is not None:
            extracted[label] = validated_value

    return {
        label: validate_entity(label, value)
        for label, value in extracted.items()
    }


def rule_extract_entities(text):
    """Validated rules only; no trained model required."""
    if not isinstance(text, str) or not text.strip():
        return dict.fromkeys(ENTITY_LABELS)
    results = {}
    for extractor in (extract_financial_entities, extract_person_entities,
                      extract_property_entities, extract_tenancy_dates):
        results.update(extractor(text))
    return {label: validate_entity(label, results.get(label)) for label in ENTITY_LABELS}
