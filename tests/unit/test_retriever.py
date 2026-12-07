import numpy as np

from app.pipeline.retriever import normalize, top_k


def test_normalize_unit_length_and_zero_rows():
    out = normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(out[0], [0.6, 0.8])
    assert np.allclose(out[1], [0.0, 0.0])


def test_top_k_known_vectors():
    chunks = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
    claims = np.array([[1, 0.1], [0.1, 1]], dtype=float)
    idx, scores = top_k(claims, chunks, 2)
    assert idx.tolist() == [[0, 2], [1, 2]]
    assert scores.shape == (2, 2)
    assert scores[0, 0] > scores[0, 1]
    assert np.all((scores >= 0) & (scores <= 1))


def test_top_k_larger_than_chunks_is_capped():
    idx, scores = top_k(np.array([[1.0, 0.0]]), np.array([[1.0, 0.0]]), 5)
    assert idx.shape == (1, 1) and scores.shape == (1, 1)
    assert np.isclose(scores[0, 0], 1.0)


def test_negative_cosine_clipped_to_zero():
    _, scores = top_k(np.array([[1.0, 0.0]]), np.array([[-1.0, 0.0]]), 1)
    assert scores[0, 0] == 0.0


def test_no_chunks_gives_empty_result():
    idx, scores = top_k(np.array([[1.0, 0.0]]), np.empty((0, 2)), 3)
    assert idx.shape == (1, 0) and scores.shape == (1, 0)


def test_single_vector_inputs_are_accepted():
    idx, _ = top_k(np.array([1.0, 0.0]), np.array([[1.0, 0.0], [0.0, 1.0]]), 1)
    assert idx.tolist() == [[0]]
