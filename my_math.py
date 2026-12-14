from numpy import array, ndarray, shape, zeros
import numpy as np


def my_dot(A: ndarray, B: ndarray) -> float:
    return sum (A[i] * B[i] for i in range(len(A)))




def my_matmul(A: ndarray, B: ndarray) -> ndarray:
    N,M = shape(A)[0]
   
    return array([[my_dot(A[i,:], B[:,j]) for j in range(M)] for i in range(N)])




def my_inv(A: ndarray) -> ndarray:
    N = shape(A)[0]
    I = np.eye(N)
    A_inv = np.zeros_like(A)
    for i in range(N):
        A_inv[:,i] = np.linalg.solve(A, I[i])
    return A_inv




def my_matvec(A: ndarray, b: ndarray) -> ndarray:
    N, M = shape(A)
    return array([my_dot(A[i], b) for i in range(N)])




def my_transpose(A: ndarray) -> ndarray:
    N, M = shape(A)
    return array([[A[j][i] for j in range(N)] for i in range(M)])


def my_lagrange(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    n = len(xp)
    resultado = np.zeros_like(x, dtype=float)
   
    for i in range(n):
        Li = np.ones_like(x, dtype=float)
        for j in range(n):
            if j != i:
                Li *= (x - xp[j]) / (xp[i] - xp[j])
        resultado += fp[i] * Li
       
    return resultado


def my_sum(x):
    """Suma vectorizada por parejas; admite un vector, incluso vacío."""
    n = len(x)
    if n == 0:
        return 0.0
    if n == 1:
        return x[0]
    # Sumamos parejas simultáneamente y conservamos el último si n es impar.
    pares = x[:n-1:2] + x[1:n:2]
    return my_sum(pares) + (x[-1] if n % 2 else 0.0)


# Explicación oral: reducimos el vector a la mitad con cada llamada, sin
# recorrer las 1000 muestras una a una y sin usar np.sum.




def my_mean(x):
    if len(x) == 0:
        raise ValueError('Vector vacío.')
    return my_sum(x) / len(x)


def my_newton(f, dt, t0):
    t = t0
    error = 1




    while abs(error) >= 1e-10:
        error = -f(t)/dt(t)
        t = t + error




    return t




def my_gauss (A, b):
    n = len(b)
    x = zeros(n)
    for i in range (0,n):
        for k in range (i+1,n):
            c = A[k,i]/A[i,i]
            A[k,:] = A[k,:] - c*A[i,:]
            b[k] = b[k] - c*b[i]
    for i in range (n-1,-1,-1):
        x[i] = (b[i] - my_dot(A[i,i+1:], x[i+1:]))/A[i,i]
    return x


def my_trapecio(t, R):
    dt = t[1] - t[0]
    resultado = R[0] + R[-1]
    for i in range(1, len(R)-1):
        resultado += 2*R[i]


    volumen = (dt/2)*resultado


    return volumen





