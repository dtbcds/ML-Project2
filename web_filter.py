"""Rule-based selection of longer English FineWeb documents."""


def long_english(document, record):
    score = record.get("language_score") or 0
    tokens = record.get("token_count") or 0
    return score >= 0.92 and 200 <= tokens <= 8192
