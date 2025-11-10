import numpy as np
#Table for AND
X = np.array([
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 1],    
])

def sigmoid(x):
    return 1. / (1. + np.exp(-x))

def dj_dw(X, w1, w2, b, flag):
    
    cost = 0.0
    for inp in X:
        x1 = inp[0]
        x2 = inp[1]
        y  = inp[2]
        multiplier = x1 if flag == 0 else x2
        f_X = (w1*x1 + w2*x2 + b)
        f_X = sigmoid(f_X)
        cost += 2 * (f_X - y) * f_X * (1 - f_X) * multiplier

    return cost / X.shape[0]

def dj_db(X, w1, w2, b):
    
    cost = 0.0
    for inp in X:
        x1 = inp[0]
        x2 = inp[1]
        y  = inp[2]
        f_X = (w1*x1 + w2*x2 + b)
        f_X = sigmoid(f_X)
        cost += 2 * (f_X - y) * f_X * (1 - f_X)

    return cost / X.shape[0]

def compute_cost(X, w1, w2, b):
    cost = 0.0
    for inp in X:
        x1 = inp[0]
        x2 = inp[1]
        y  = inp[2]
        f_X = (w1*x1 + w2*x2 + b)
        f_X = sigmoid(f_X)
        error = f_X - y
        cost += error**2
    
    return cost / X.shape[0]

def train(w1, w2, b, X, epochs, alpha):

    for _ in range(epochs):
        w1 -= alpha * dj_dw(X, w1, w2, b, 0)
        w2 -= alpha * dj_dw(X, w1, w2, b, 1)
        b  -= alpha * dj_db(X, w1, w2, b)

        if _ % 10000 == 0:
            print(f'Epoch {_ + 10000}')
            print(f'w1 = {w1}, w2 = {w2}, b = {b}')
            print(f'Error = {compute_cost(X, w1, w2, b)}')
    return w1, w2, b
    

def main():
    w1 = np.random.rand()
    w2 = np.random.rand()
    b  = np.random.rand()
    
    for a in X:
        print(f'{a[0]} <OP> {a[1]} = {a[2]}')
    w1, w2, b = train(w1, w2, b, X, epochs = 50000, alpha=1e-2)

    for a in X:
        print(f'{a[0]} <OP> {a[1]} --> {1 if sigmoid(a[0]*w1+ a[1]*w2 + b) > .5 else 0}')

main()