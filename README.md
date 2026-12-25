# Enterprise Policy & Compliance Agent

A Python project focused on building a vector-based document retrieval engine from scratch, applying the linear algebra concepts studied in *Mathematics of Machine Learning* by Tivadar Danka.

The current implementation retrieves relevant policy text using Bag of Words vectorization and cosine similarity. The retrieval algorithms are implemented in pure Python, without NumPy, pretrained embeddings, vector databases, or machine learning frameworks.

## Implemented components

| Module | Functionality |
| --- | --- |
| `vector.py` | Dimension validation, vector addition, subtraction, scalar multiplication and dot product |
| `norms.py` | L1, L2 and infinity norms |
| `distance.py` | Euclidean and Manhattan distances |
| `similarity.py` | L2 normalization and cosine similarity |
| `vectorizer.py` | Tokenization, vocabulary construction and Bag of Words vectorization |
| `retrieval.py` | Document indexing, query scoring, ranking and threshold-based top-K retrieval |

## Mathematical foundations

- Vectors and vector spaces
- Linear combinations and basis vectors
- Norms and distances
- Inner products
- Vector normalization
- Cosine similarity

Each unique word in the shared vocabulary represents a coordinate dimension. Documents and queries are represented as word-count vectors in the same vector space.

Cosine similarity compares the directions of two nonzero vectors, independently of their magnitudes:

$$
\operatorname{cos}(\mathbf{a},\mathbf{b})
= \frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert_2\lVert\mathbf{b}\rVert_2}
$$

## Retrieval pipeline

```mermaid
flowchart TD
    A[Document collection] --> B[Tokenization]
    B --> C[Shared vocabulary]
    C --> D[Document vectors]
    E[User query] --> F[Query vector using the shared vocabulary]
    D --> G[Cosine similarity]
    F --> G
    G --> H[Document ranking]
    H --> I[Threshold filtering and top-K results]
```

The document index is constructed first. Each search then converts the user's query into the same vector space, scores the query against all document vectors and ranks the results.

## Run the project

From the project directory:

```bash
python -m src.retrieval
```

### Example output

```text
Enter your query: annual leave
Score: 0.7071 | Employees receive annual leave.
Score: 0.3536 | Employees receive sick leave.
```

The demonstration uses illustrative policy sentences. The similarity threshold filters out scores below the selected minimum.

## Current scope

The implementation is a lexical, in-memory retrieval engine. It compares word frequencies rather than learned semantic meaning and does not use an LLM. The current ASCII punctuation tokenizer is basic, and the retrieval threshold has not been evaluated against a labeled dataset.

## Author

Haris Behzad
