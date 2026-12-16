"""Rebuild the persisted Chroma collection from data/help_center.json."""
from app import retrieval

col, shape = retrieval.build_index()
print(f"collection '{col.name}': {col.count()} documents, vectors {shape}")
