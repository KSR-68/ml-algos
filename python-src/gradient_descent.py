import numpy as np

# f_X = 0.5 * X + 0.5


def dj_dw(X, T, w, b):
    cost = 0.0
    for x_i, y in zip(X, T):
        cost += ((w * x_i + b) - y) * x_i
    
    return cost / X.size

def dj_db(X, T, w, b):
    cost = 0.0
    for x_i, y in zip(X, T):
        cost += ((w * x_i + b) - y)
    
    return cost / X.size

def compute_cost(w, b, X, T):
    cost = 0.0
    for x_i, y in zip(X, T):
        cost += (w * x_i + b - y)**2
    
    return cost / (2 * X.size)

def gradient_descent(w, b, X, T, epochs, alpha):
    
    for epoch in range(epochs):
        w_temp  = alpha * dj_dw(X, T, w, b)
        b_temp  = alpha * dj_db(X, T, w, b) 

        w -= w_temp
        b -= b_temp
        if (epoch+1) % 10000 == 0:
            print(f'Epoch: {epoch + 1}-----> W: {w}  B = {b}')
            print(f'Cost : {compute_cost(w, b, X, T)} \n')

    return w, b

def main():
    X = np.arange(1, 11, dtype=float)
    T = 0.5 * X + 0.5
    w = np.random.rand()
    b = np.random.rand()
    for x, t in zip(X, T):
        print(f'{x} -> {t}')
    w, b = gradient_descent(w, b, X, T, epochs = 50000, alpha=1e-4)
    # print(w)
    # print(b)
    print(f'Predict 11 {w * 11 + b}')
main()