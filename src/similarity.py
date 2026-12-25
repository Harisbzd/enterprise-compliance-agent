from src.vector import scalar_multiply , dot_product
from src.norms import l2_norm


# Converts a nonzero vector into a unit vector while preserving its direction.
def normalize_vector(a):
    norm = l2_norm(a)

    if norm == 0:
        raise ValueError("Cannot normalize a zero vector")

    k = 1 / norm
    return scalar_multiply(a, k)


# Measures the directional similarity between two vectors on a scale from -1 to 1.
def cosine_similarity(a, b):
    a = normalize_vector(a)
    b = normalize_vector(b)
    return dot_product(a, b)