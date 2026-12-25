from src.vector import vector_subtract
from src.norms import l2_norm , l1_norm


# Euclidean distance allows us to measure how far apart two document vectors are in a vector space.
def euclidean_distance(a, b):
    difference_vector = vector_subtract(a, b)
    return l2_norm(difference_vector)

# Manhattan distance measures the total absolute difference between corresponding vector components.
def manhattan_distance(a, b):
    difference_vector = vector_subtract(a, b)
    return l1_norm(difference_vector)


    



    

    
    