import string

# Converts raw text into lowercase words by removing punctuation and splitting the text into individual tokens.
def tokenize(text):
    text = text.lower()

    for char in string.punctuation:
        text = text.replace(char, " ")
    return text.split()


# Builds a shared vocabulary from all documents. Each unique word is assigned an index representing a coordinate dimension in the vector space.
def build_vocabulary(documents):
    word_dictionary = {}

    for document in documents:
        tokens = tokenize(document)

        for token in tokens:
            if token not in word_dictionary:
                word_dictionary[token] = len(word_dictionary)
    return word_dictionary


# Converts text into a numerical word-count vector using the shared vocabulary (Bag of Words representation).
def text_to_vector(text, vocabulary):
    dimension = len(vocabulary)
    vector = [0] * dimension # Initialize a zero vector in R^n.
    tokens = tokenize(text)

    for token in tokens:
        if token in vocabulary:
            index = vocabulary[token]
            vector[index] += 1    # Increment the word count at its corresponding coordinate.
    return vector





















# if __name__ == "__main__":
#     documents = [
#         "Employees receive annual leave.",
#         "Employees receive sick leave."
#     ]

#     vocabulary = build_vocabulary(documents)

#     print(text_to_vector(documents[0], vocabulary))
#     print(text_to_vector(documents[1], vocabulary))
#     print(text_to_vector("leave leave sick", vocabulary))
        
    
    
    
    