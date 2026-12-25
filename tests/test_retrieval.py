import math
import unittest

from src.vectorizer import tokenize, build_vocabulary, text_to_vector
from src.retrieval import (
    build_index,
    search,
    rank_documents,
    top_k_retrieval
)


class VectorizerTests(unittest.TestCase):

    def setUp(self):
        self.documents = [
            "Employees receive annual leave.",
            "Employees receive sick leave."
        ]

        self.vocabulary = build_vocabulary(self.documents)

    def test_tokenization(self):
        self.assertEqual(tokenize("Hello, World!"), ["hello", "world"])

    def test_vocabulary(self):
        expected = {
            "employees": 0,
            "receive": 1,
            "annual": 2,
            "leave": 3,
            "sick": 4
        }

        self.assertEqual(self.vocabulary, expected)

    def test_document_vectorization(self):
        result = text_to_vector(self.documents[0], self.vocabulary)
        self.assertEqual(result, [1, 1, 1, 1, 0])

    def test_repeated_and_unknown_tokens(self):
        result = text_to_vector(
            "leave leave sick football", self.vocabulary
        )

        self.assertEqual(result, [0, 0, 0, 2, 1])

    def test_empty_text(self):
        self.assertEqual(
            text_to_vector("", self.vocabulary),
            [0] * 5
        )


class RetrievalTests(unittest.TestCase):

    def setUp(self):
        self.documents = [
            "Employees receive annual leave.",
            "Employees receive sick leave.",
            "Managers approve procurement requests.",
            "Employees must follow security policies."
        ]

        self.vocabulary, self.vectors = build_index(self.documents)

    def test_index_dimensions(self):
        self.assertEqual(len(self.vectors), len(self.documents))

        for vector in self.vectors:
            self.assertEqual(len(vector), len(self.vocabulary))

    def test_search_scores(self):
        scores = search(
            "annual leave", self.vocabulary, self.vectors
        )

        self.assertAlmostEqual(scores[0], 1 / math.sqrt(2))
        self.assertAlmostEqual(scores[1], 1 / (2 * math.sqrt(2)))
        self.assertEqual(scores[2], 0)

    def test_unknown_query(self):
        with self.assertRaises(ValueError):
            search("football", self.vocabulary, self.vectors)

    def test_ranking(self):
        result = rank_documents(
            ["A", "B", "C"],
            [0.2, 0.9, 0.5]
        )

        self.assertEqual(
            result,
            [("B", 0.9), ("C", 0.5), ("A", 0.2)]
        )

    def test_top_k_threshold(self):
        ranked = [("A", 0.9), ("B", 0.4), ("C", 0)]

        self.assertEqual(top_k_retrieval(ranked, 3), ranked[:2])
        self.assertEqual(top_k_retrieval(ranked, 1), ranked[:1])
        self.assertEqual(
            top_k_retrieval(ranked, 3, threshold=0.4),
            ranked[:2]
        )
        self.assertEqual(
            top_k_retrieval(ranked, 3, threshold=0.95),
            []
        )

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            top_k_retrieval([], 0)

    def test_end_to_end_retrieval(self):
        cases = [
            ("annual leave", self.documents[0]),
            ("procurement requests", self.documents[2]),
            ("security policies", self.documents[3])
        ]

        for query, expected in cases:
            with self.subTest(query=query):
                scores = search(query, self.vocabulary, self.vectors)
                ranked = rank_documents(self.documents, scores)
                results = top_k_retrieval(ranked, 2)

                self.assertEqual(results[0][0], expected)

                for document, score in results:
                    self.assertGreaterEqual(score, 0.1)