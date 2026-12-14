import physics3
import gui


# Calculos para la gráfica 1
retardos = physics3.calibracion(physics3.A_cal, physics3.b_cal)
residuo = physics3.my_matvec(physics3.A_cal, retardos) - physics3.b_cal
error = physics3.my_sum(residuo ** 2) ** 0.5




resultados = {
    'retardos': retardos,
    'error': error,
    'm': physics3.m,
    'c': physics3.c,
    'r2': physics3.r2,
    'recta': physics3.recta_ajustada,
    'rho': physics3.rho,
    'v': physics3.v,
    'a': physics3.a,
    'tasa': physics3.R_ajustada,
    'tasa_ruidosa': physics3.R_sin_ajustar,
    'total_gb': physics3.volumen_trapecio_ajustado / 1000,
    't': physics3.t,
    'h': physics3.h,
    'P_rx': physics3.P_rx,
    'b_cal': physics3.b_cal,
}


# Abrimos la interfaz gráfica
gui.launch_dashboard(resultados)

