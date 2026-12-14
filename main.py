"""Punto de entrada: calcula, informa y abre una única GUI."""
import contextlib
import importlib
import io


import gui




def _load_physics3():
    # physics3 imprime sus resultados al importarse; main conserva el informe
    # actual y evita duplicarlos.
    with contextlib.redirect_stdout(io.StringIO()):
        return importlib.import_module('physics3')




def _interpolated_crossing(physics, threshold):
    differences = physics.h - threshold
    crossing = physics.np.flatnonzero(differences[:-1] * differences[1:] <= 0)
    if not len(crossing):
        return None
    index = crossing[0]
    fraction = -differences[index] / (differences[index + 1] - differences[index])
    return physics.t[index] + fraction * (physics.t[index + 1] - physics.t[index])




def run_full_mission_analysis(physics=None):
    if physics is None:
        physics = _load_physics3()
    retardos = physics.calibracion(physics.A_cal, physics.b_cal)
    residuo = physics.my_matvec(physics.A_cal, retardos) - physics.b_cal
    error = physics.my_sum(residuo ** 2) ** 0.5
    total_gb = physics.my_trapecio(physics.t, physics.R_ajustada) / 1000
    return dict(
        retardos=retardos,
        error=error,
        m=physics.m,
        c=physics.c,
        r2=physics.r2,
        recta=physics.recta_ajustada,
        rho=physics.rho,
        tcrit=_interpolated_crossing(physics, 375),
        v=physics.v,
        a=physics.a,
        tasa=physics.R_ajustada,
        tasa_ruidosa=physics.R_sin_ajustar,
        total_gb=total_gb,
        t=physics.t,
        h=physics.h,
        P_rx=physics.P_rx,
        b_cal=physics.b_cal,
    )




def print_physical_report(r):
    print('STARLINK | PEI2 | Telemetría simulada de 120 min')
    print(f'1. Retardos corregidos: {r["retardos"]} (unidad no indicada).')
    print(f'   Residuo: {r["error"]:.2e}. Eliminamos el acoplamiento del modelo.')
    print(f'2. Pendiente: {r["m"]:.5f} dBm/min; origen: {r["c"]:.3f} dBm; R²: {r["r2"]:.4f}.')
    print('   La potencia recibida disminuye durante la maniobra.')
    print(f'3. Densidad inicial: {r["rho"][0]:.3e} kg/m³; final: {r["rho"][-1]:.3e} kg/m³.')
    print(f'   Disminuye por un factor de {r["rho"][0]/r["rho"][-1]:.2f} durante el ascenso.')
    if r['tcrit'] is None:
        print('4. 375 km no alcanzados durante la misión.')
    else:
        print(f'4. El umbral supuesto de 375 km se alcanza en {r["tcrit"]:.4f} min.')
    print(f'5. Velocidad radial: {min(r["v"]):.3f} a {max(r["v"]):.3f} m/s.')
    print(f'   Aceleración radial: {min(r["a"]):.5f} a {max(r["a"]):.5f} m/s².')
    print('   El ascenso es continuo, con variaciones en su ritmo.')
    print(f'6. Volumen total (curva ajustada): {r["total_gb"]:.5f} GB = {r["total_gb"]*1000:.2f} MB.')
    print('   Integral numérica de la tasa calculada a partir de la potencia ajustada.')
    print(f'Altitud final simulada: {r["h"][-1]:.3f} km; no es la órbita operativa.')




def main():
    physics = _load_physics3()
    results = run_full_mission_analysis(physics)
    print_physical_report(results)
    gui.launch_dashboard(results)




if __name__ == '__main__':
    main()


# Explicación oral: main coordina el cálculo, el informe y la interfaz.





