import numpy as  np
import matplotlib.pyplot as plt
from my_math import my_newton, my_matmul, my_inv, my_matvec, my_transpose , my_lagrange, my_sum, my_mean, my_trapecio
from matplotlib.widgets import Slider


# DATOS
 # Semilla para reproducibilidad
np . random . seed (42)




 # Tiempo de la mision [ minutos ]
t = np . linspace (0 , 120 , 1000)




 # Altitud registrada por telemetria [km] (con ligeras oscilaciones )
h = 250 + 1.2 * t + 5 * np . sin (0.1 * t )




 # Potencia de señal recibida en la estacion terrestre ( Gateway ) [dBm]
P_rx = -40 - 0.15 * t + 1.5 * np . random . randn (1000)




 # Datos atmosfericos tabulados de la U.S. Standard Atmosphere
h_tab = np . array ([200 , 300 , 400 , 500 , 600]) # Altitud [km]
rho_tab = np . array ([2.789e-10 , 1.95e-11 , 2.82e-12 , 5.21e-13 , 1.13e-13])




 # Matriz de acoplamiento de la antena phased - array y retardos medidos
A_cal = np . array ([[1.20 , 0.30 , 0.10] ,
[0.20 , 1.05 , 0.20] ,
[0.10 , 0.15 , 1.10]])
b_cal = np . array ([15.2 , 12.5 , 14.8])






#*********************
#  PASO 1 - CALIBRACIÓN
#*********************
def calibracion(A:np.ndarray, b:np.ndarray) -> np.ndarray:
    A_inv = my_inv(A)
    X = my_matvec(A_inv, b)
    return X




print("X->Coeficientes de calibración:", calibracion(A_cal, b_cal))








#**********************
#PASO 2 - ATENUACIÓN DE SEÑAL
#*********************
def regresion_lineal(x: np.ndarray, y: np.ndarray):
    # Comprobación de los datos
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Datos incompatibles.")


    if my_sum((x - my_mean(x))**2) == 0:
        raise ValueError("Las abscisas son iguales.")


    # Matriz de Vandermonde de grado 1
    A = np.array([x**0, x]).T


    # Matriz transpuesta
    AT = A.T


    # Producto matricial A transpuesta por A
    ATA = np.array([
        my_matvec(AT, A[:, 0]),
        my_matvec(AT, A[:, 1])
    ]).T


    # Producto A transpuesta por y
    ATy = my_matvec(AT, y)


    # Resolución de las ecuaciones normales
    w = my_matvec(my_inv(ATA), ATy)


    # Coeficientes de la recta
    c = w[0]
    m = w[1]


    # Recta de regresión
    recta = m * x + c


    # Coeficiente de determinación R²
    ss_res = my_sum((y - recta)**2)
    ss_tot = my_sum((y - my_mean(y))**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")


    return m, c, r2




# Ejecutar el ajuste con los datos reales (t, P_rx)
m, c, r2 = regresion_lineal(t, P_rx)
recta_ajustada = m * t + c


print("\n-> Resultados de atenuación de señal:")
print(f"Pendiente (m): {m:.4f} dBm/min")
print(f"Ordenada en el origen (c): {c:.4f} dBm")
print(f"Coeficiente R²: {r2:.4f}")




#**********************
#PASO 3 - DENSIDAD ATMOSFÉRICA
#*********************
# Datos atmosfericos tabulados de la U.S. Standard Atmosphere
h_tab = np . array ([200 , 300 , 400 , 500 , 600]) # Altitud [km]
rho_tab = np . array ([2.789e-10 , 1.95e-11 , 2.82e-12 , 5.21e-13 , 1.13e-13])
h = 250 + 1.2*t + 5*np.sin (0.1 * t )  # Introducir altitud en km


if np.all((h >= h_tab[0]) & (h <= h_tab[-1])):
    # Interpolación en escala logarítmica para respetar el decaimiento exponencial
    log_rho = my_lagrange(h, h_tab, np.log(rho_tab))
    rho = np.exp(log_rho)


    # Mostrar resultados clave
    print("-> Resultados de densidad atmosférica:")
    print(f"Densidad inicial (h = {h[0]:.1f} km): {rho[0]:.3e} kg/m^3")
    print(f"Densidad final   (h = {h[-1]:.1f} km): {rho[-1]:.3e} kg/m^3")






#**********************
#PASO 4 - ALTITUD CRITICA
#*********************


# 1. Datos y funciones originales
umbral = 375
t0 = 100


def f(t):
    return 250 + 1.2*t + 5*np.sin(0.1*t) - umbral


def dt(t):
    return 1.2 + 0.5*np.cos(0.1*t)


def my_newton(f, dt, t0):
    t = t0
    error = 1
    while abs(error) >= 1e-10:
        error = -f(t)/dt(t)
        t = t + error
    return t


# Cálculo inicial
t = np.linspace(0, 120, 1000)
altitud = 250 + 1.2*t + 5*np.sin(0.1*t)
t_crit = my_newton(f, dt, t0)


#**********************
#PASO 5 - CINEMÁTICA DEL SATÉLITE
#*********************


t_s = [t[i] * 60 for i in range(len(t))]
h_m = [h[i] * 1000 for i in range(len(h))]




# Separación entre puntos de tiempo [segundos]
dt = t_s[1] - t_s[0]




# Listas para guardar velocidad y aceleración
v = [0] * len(h_m)
a = [0] * len(h_m)




# 1. Derivada adelantada: primer punto
v[0] = (-3*h_m[0] + 4*h_m[1] - h_m[2]) / (2*dt)
a[0] = (h_m[0] - 2*h_m[1] + h_m[2]) / (dt**2)




# 2. Derivada central: puntos interiores
for i in range(1, len(h_m)-1):
    v[i] = (h_m[i+1] - h_m[i-1]) / (2*dt)
    a[i] = (h_m[i-1] - 2*h_m[i] + h_m[i+1]) / (dt**2)




# 3. Derivada atrasada: último punto
v[-1] = (3*h_m[-1] - 4*h_m[-2] + h_m[-3]) / (2*dt)
a[-1] = (h_m[-3] - 2*h_m[-2] + h_m[-1]) / (dt**2)




# Mostrar resultados
print("Altitud inicial:", h[0], "km")
print("Altitud final:", h[-1], "km")




print("Velocidad inicial:", v[0], "m/s")
print("Velocidad final:", v[-1], "m/s")




print("Aceleración inicial:", a[0], "m/s²")
print("Aceleración final:", a[-1], "m/s²")




print("Velocidad mínima:", min(v), "m/s")
print("Velocidad máxima:", max(v), "m/s")




print("Aceleración mínima:", min(a), "m/s²")
print("Aceleración máxima:", max(a), "m/s²")


#**********************
#PASO 6 - TELEMETRÍA DE DATOS TRANSMITIDOS
#*********************
P_rx_ajustada = recta_ajustada
R_sin_ajustar = 10 * 10**((P_rx + 60)/20)
R_ajustada = 10 * 10**((P_rx_ajustada + 60)/20)


# 2. Calcular tasa de transmisión [MB/min]
R = 10 * 10**((P_rx + 60)/20)
# 4. Integración por trapecios




# 4. Calcular volúmenes
volumen_trapecio_ajustado = my_trapecio(t, R_ajustada)


print("Volumen ajustado (Trapecios):", volumen_trapecio_ajustado/1000, "GB")





