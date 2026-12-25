## L1 regularization. , sparse representations and Manhattan distance.
def l1_norm(a):
    n = len(a)
    result = 0
    for i in range(n):
        result += abs(a[i])
    return result


#L2 regularization , pythogorean theorm 

def l2_norm(a):
    n = len(a)
    result = 0

    for i in range(n):
        result += a[i] ** 2
    return result ** 0.5

# infinity norm 

def infinity_norm(a):
    n = len(a)
    max_value = 0

    for i in range(n):
        if abs(a[i]) > max_value:
            max_value = abs(a[i])
    return max_value

