from numpy import array, ndarray, shape, zeros
import numpy as np


def my_dot(A: ndarray, B: ndarray) -> float:
    return sum (A[i] * B[i] for i in range(len(A)))




def my_matmul(A: ndarray, B: ndarray) -> ndarray:
    N,M = shape(A)[0], shape(B)[1]
   
    return array([[my_dot(A[i,:], B[:,j]) for j in range(M)] for i in range(N)])




def my_matvec(A: ndarray, b: ndarray) -> ndarray:
    N, M = shape(A)
    return array([my_dot(A[i], b) for i in range(N)])




def my_transpose(A: ndarray) -> ndarray:
    N, M = shape(A)
    return array([[A[j][i] for j in range(N)] for i in range(M)])




def my_gauss(A: ndarray, b: ndarray) -> ndarray:
    A = array(A, dtype=float)
    b = array(b, dtype=float)
    N=len(b)
    x=zeros(N)
    for i in range (0,N-1):
        for k in range(i+1,N):
            c=A[k,i]/A[i,i]
            A[k,:]=A[k,:]-c*A[i,:]
            b[k]=b[k]-c*b[i]
        for i in range(N-1,-1,-1):
            x[i]=(b[i]-my_dot(A[i,i+1:],x[i+1:]))/A[i,i]
    return x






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




def my_newton(f, dt, t0):
    t = t0
    error = 1


    while abs(error) >= 1e-10:
        error = -f(t)/dt(t)
        t = t + error


    return t


def my_trapecio(t, R):
    dt = t[1] - t[0]
    resultado = R[0] + R[-1]
    for i in range(1, len(R)-1):
        resultado += 2*R[i]


    volumen = (dt/2)*resultado


    return volumen



