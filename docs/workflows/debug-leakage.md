# Debug Leakage

For any held-out target edge, confirm the edge identifier is absent from the training `GraphBundle` before fitting spectral embeddings, node2vec walks, and GCN batches. Run `pytest tests/test_splits.py -v` after editing split logic.
