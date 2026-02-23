def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50):
    """
    Splits text into overlapping word chunks.
    """
    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]

        if not chunk_words:
            break

        chunks.append(" ".join(chunk_words))

        start += chunk_size - overlap

    return chunks