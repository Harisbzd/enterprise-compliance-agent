# validating a vectors dimensons 
def validate_dimensions(a, b):
    if len(a) != len(b):
        raise ValueError("Vectors must have equal dimensions")
     
# additoin for the two vectors   
def vector_add(a, b):
    validate_dimensions(a, b)
    n = len(a)
    resultant_vector = []
    for i in range(n):
        resultant_vector.append(a[i] + b[i])
    return resultant_vector
        
## subtraction of the two vectors  
def vector_subtract(a, b):
    validate_dimensions(a,b)
    n = len(a)
    difference_vector = []    
    for i in range(n):
        difference_vector.append(a[i] - b[i])       
    return difference_vector

## scalar multplicaton of two vectors
def scalar_multiply(a, k):
    n=len(a)
    scaled_vector = []    
    for i in range(n):
        scaled_vector.append(k*a[i])       
    return scaled_vector
    
      
# dot profuct of two vectors
def dot_product(a, b):
    validate_dimensions(a, b)
    n = len(a)
    result = 0
    for i in range(n):
        result += a[i] * b[i]
    return result

    
        
    
    
    
    
    
    
    
