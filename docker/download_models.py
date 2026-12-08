"""Build-time only: fetch the Hugging Face weights into the image so runtime stays offline."""

from sentence_transformers import CrossEncoder, SentenceTransformer

SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
CrossEncoder("cross-encoder/nli-deberta-v3-small", device="cpu")
CrossEncoder("MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", device="cpu")
print("Hugging Face models cached.")
