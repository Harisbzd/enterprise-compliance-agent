import math
import unittest

from src.vector import (
    validate_dimensions,
    vector_add,
    vector_subtract,
    scalar_multiply,
    dot_product
)
from src.norms import l1_norm, l2_norm, infinity_norm
from src.distance import euclidean_distance, manhattan_distance
from src.similarity import normalize_vector, cosine_similarity


class VectorTests(unittest.TestCase):

    def test_equal_dimensions(self):
        self.assertIsNone(validate_dimensions([1, 2], [3, 4]))

    def test_unequal_dimensions(self):
        with self.assertRaises(ValueError):
            validate_dimensions([1], [2, 3])
    def test_add(self):
            self.assertEqual(vector_add([1, 2], [3, 4]), [4, 6])

    def test_subtraction(self):
        self.assertEqual(vector_subtract([1, 2], [3, 4]), [-2, -2])

    def test_scalar_multiplication(self):
        self.assertEqual(scalar_multiply([2, 4, 6], 0.5), [1, 2, 3])

    def test_dot_product(self):
        self.assertEqual(dot_product([1, 2, 3], [4, 5, 6]), 32)

    def test_dimension_validation_is_reused(self):
        for operation in (vector_add, vector_subtract, dot_product):
            with self.subTest(operation=operation.__name__):
                with self.assertRaises(ValueError):
                    operation([1], [2, 3])


class GeometryTests(unittest.TestCase):

    def test_norms(self):
        self.assertEqual(l1_norm([-2, 3, -4]), 9)
        self.assertAlmostEqual(l2_norm([3, 4]), 5)
        self.assertEqual(infinity_norm([-8, 3, 5]), 8)

    def test_zero_norms(self):
        for norm in (l1_norm, l2_norm, infinity_norm):
            with self.subTest(norm=norm.__name__):
                self.assertEqual(norm([0, 0]), 0)

    def test_distances(self):
        self.assertAlmostEqual(euclidean_distance([2, 3], [5, 7]), 5)
        self.assertEqual(manhattan_distance([2, 3], [5, 7]), 7)

    def test_normalization(self):
        normalized = normalize_vector([3, 4])

        self.assertAlmostEqual(normalized[0], 0.6)
        self.assertAlmostEqual(normalized[1], 0.8)
        self.assertAlmostEqual(l2_norm(normalized), 1)

    def test_zero_vector_normalization(self):
        with self.assertRaises(ValueError):
            normalize_vector([0, 0])

    def test_cosine_similarity(self):
        cases = [
            ([3, 4], [6, 8], 1),
            ([1, 0], [0, 1], 0),
            ([1, 2], [-1, -2], -1),
            ([1, 0], [1, 1], 1 / math.sqrt(2))
        ]

        for a, b, expected in cases:
            with self.subTest(a=a, b=b):
                self.assertAlmostEqual(
                    cosine_similarity(a, b), expected
                )

    def test_cosine_similarity_with_zero_vector(self):
        with self.assertRaises(ValueError):
            cosine_similarity([0, 0], [1, 2])