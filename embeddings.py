from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

def embed_texts(texts: list[str]) -> list[list[float]]:
    return model.encode(texts).tolist()