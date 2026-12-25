from src.vectorizer import build_vocabulary, text_to_vector
from src.similarity import cosine_similarity
from src.norms import l2_norm


# INDEXING: Builds a shared vocabulary and converts each document into a numerical vector for efficient retrieval.
def build_index(documents):
    vocabulary = build_vocabulary(documents)
    document_vectors = []

    for document in documents:
        vector = text_to_vector(document, vocabulary)
        document_vectors.append(vector)
    return vocabulary, document_vectors


# SEARCHING: Converts the user's query into the same vector space and measures its similarity to every indexed document.
def search(query, vocabulary, document_vectors):
    query_vector = text_to_vector(query, vocabulary)
    scores = []

    if l2_norm(query_vector) == 0:  # Cosine similarity is undefined for a zero vector.
        raise ValueError("Query contains no words from the vocabulary")

    for document in document_vectors:
        similarity_score = cosine_similarity(query_vector, document)
        scores.append(similarity_score)
    return scores


# RANKING: Pairs each document with its similarity score and sorts the results from most to least relevant.
def rank_documents(documents, scores):
    ranked_documents = []
    n = len(documents)

    for i in range(n):
        document_score = (documents[i], scores[i])
        ranked_documents.append(document_score)
    ranked_documents.sort(key=lambda x: x[1], reverse=True) # Sort by similarity score in descending order.
    return ranked_documents


# Returns up to K relevant documents, filtering out results
# whose similarity scores fall below the minimum threshold.
def top_k_retrieval(ranked_documents, k, threshold=0.1):
    if k < 1:
        raise ValueError("K must be greater than zero")

    filtered_documents = []

    for document, score in ranked_documents:
        if score >= threshold:
            filtered_documents.append((document, score))

    return filtered_documents[:k]










if __name__ == "__main__":
    documents = [
        "Employees receive annual leave.",
        "Employees receive sick leave.",
        "Managers approve procurement requests.",
        "Employees must follow security policies."
    ]

    vocabulary, document_vectors = build_index(documents)

    query = input("Enter your query: ")

    scores = search(query, vocabulary, document_vectors)
    ranked_documents = rank_documents(documents, scores)
    results = top_k_retrieval(ranked_documents, 2)

    for document, score in results:
        print(f"Score: {score:.4f} | {document}")