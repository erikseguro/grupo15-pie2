"""Panel interactivo: una figura, seis vistas y un slider de altitud."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import RadioButtons, Slider




def _critical_time(t, altitude, threshold):
    differences = altitude - threshold
    crossing = np.flatnonzero(differences[:-1] * differences[1:] <= 0)
    if not len(crossing):
        return None
    index = crossing[0]
    fraction = -differences[index] / (differences[index + 1] - differences[index])
    return t[index] + fraction * (t[index + 1] - t[index])




def launch_dashboard(r, show=True):
    # Diseño de una única ventana; los ejes se reutilizan al cambiar de vista.
    fig = plt.figure(figsize=(12.8, 7.6), facecolor='#edf2f7')
    fig.canvas.manager.set_window_title('Starlink | PEI2')
    fig.text(.035, .945, 'STARLINK  /  PEI2', fontsize=24, weight='bold', color='#172b46')
    fig.text(.035, .905, 'Análisis orbital y de telecomunicaciones · 120 min · 1000 muestras',
             fontsize=11, color='#48617a')
    fig.text(.035, .825, 'ANÁLISIS NUMÉRICOS', fontsize=11, weight='bold', color='#172b46')
    menu_ax = fig.add_axes([.035, .40, .245, .40], facecolor='#edf2f7')
    labels = ('1. Calibración', '2. Atenuación', '3. Densidad',
              '4. Altitud crítica', '5. Cinemática', '6. Datos transmitidos')
    radio = RadioButtons(menu_ax, labels, active=0, activecolor='#007a91')
    slider_ax = fig.add_axes([.39, .095, .48, .035], facecolor='white')
    slider = Slider(slider_ax, 'Umbral (km)', 300, 450, valinit=375, valstep=1,
                    color='#007a91')
    slider_note = fig.text(.39, .057, 'Modificad el umbral en la vista 4.', fontsize=10, color='#48617a')
    fig.text(.035, .23, 'DATOS SIMULADOS\nNo son telemetría real\nde SpaceX.', fontsize=11,
             color='#48617a', linespacing=1.5)
    main_pos = [.35, .29, .60, .51]
    ax = fig.add_axes(main_pos)
    ax2 = fig.add_axes([.35, .29, .60, .23])
    ax2.set_visible(False)
    result = fig.text(.35, .205, '', fontsize=11, color='#172b46', va='top',
                      bbox=dict(boxstyle='round,pad=.55', facecolor='white', edgecolor='#c6d3e2'))
    blue, teal, orange = '#2466a5', '#007a91', '#ba5a23'


    def style(axis, xlabel, ylabel):
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=.25)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right']].set_visible(False)


    def draw_current_section():
        ax.clear()
        ax2.clear()
        ax.set_position(main_pos)
        ax2.set_visible(False)
        selected = radio.value_selected
        slider_ax.set_visible(selected == labels[3])
        slider_note.set_visible(selected == labels[3])


        if selected == labels[0]:
            sectors = np.array([1, 2, 3])
            ax.bar(sectors - .18, r['b_cal'], .36, label='Medido', color='#a5b8cc')
            ax.bar(sectors + .18, r['retardos'], .36, label='Corregido', color=teal)
            ax.set_xticks(sectors)
            ax.set_title('01  ·  Calibración de la antena', loc='left', weight='bold')
            style(ax, 'Sector de la antena', 'Retardo (unidad no indicada)')
            ax.legend(loc='upper right')
            x1, x2, x3 = r['retardos']
            text = (f'Retardos: {x1:.3f} | {x2:.3f} | {x3:.3f}  (unidad no indicada)\n'
                    f'Residuo: {r["error"]:.2e} · Se elimina el acoplamiento del modelo.')
        elif selected == labels[1]:
            ax.scatter(r['t'], r['P_rx'], s=9, alpha=.30, color=blue, label='Telemetría ruidosa')
            ax.plot(r['t'], r['recta'], color=orange, lw=2.5, label='Mínimos cuadrados')
            ax.set_title('02  ·  Atenuación de la señal', loc='left', weight='bold')
            style(ax, 'Tiempo (min)', 'Potencia recibida (dBm)')
            ax.legend()
            text = (f'Pendiente: {r["m"]:.5f} dBm/min  |  Origen: {r["c"]:.3f} dBm  |  R²: {r["r2"]:.4f}\n'
                    'La pendiente negativa indica una caída de la potencia recibida.')
        elif selected == labels[2]:
            ax.plot(r['t'], r['rho'], color=teal, lw=2.5, label='Lagrange logarítmico')
            ax.set_ylim(min(r['rho']) * .8, max(r['rho']) * 1.25)
            ax.set_yscale('log')
            ax.set_title('03  ·  Perfil atmosférico (escala logarítmica)', loc='left', weight='bold')
            style(ax, 'Tiempo (min)', 'Densidad (kg/m³)')
            ax.legend()
            text = (f'Inicial: {r["rho"][0]:.3e} kg/m³  |  Final: {r["rho"][-1]:.3e} kg/m³\n'
                    f'La densidad cae por un factor de {r["rho"][0]/r["rho"][-1]:.1f} durante el ascenso.')
        elif selected == labels[3]:
            threshold = slider.val
            tcrit = _critical_time(r['t'], r['h'], threshold)
            ax.plot(r['t'], r['h'], color=blue, lw=2.5, label='Altitud simulada')
            ax.axhline(threshold, color=orange, ls='--', label=f'Umbral: {threshold:.0f} km')
            if tcrit is None:
                text = (f'Umbral: {threshold:.0f} km  |  No alcanzado en los 120 min.\n'
                        f'Altitud máxima simulada: {max(r["h"]):.2f} km. No extrapolamos.')
            else:
                ax.axvline(tcrit, color=teal, ls=':')
                ax.scatter(tcrit, threshold, color=orange, s=65, zorder=5, label='Cruce calculado')
                text = (f'Umbral: {threshold:.0f} km  |  Tiempo crítico: {tcrit:.4f} min\n'
                        'Cruce estimado por interpolación local entre muestras.')
            ax.set_ylim(235, max(410, threshold + 15))
            ax.set_title('04  ·  Cruce del umbral de altitud', loc='left', weight='bold')
            style(ax, 'Tiempo (min)', 'Altitud (km)')
            ax.legend(loc='upper left')
        elif selected == labels[4]:
            ax.set_position([.35, .59, .60, .21])
            ax2.set_visible(True)
            ax.plot(r['t'], r['v'], color=blue, lw=2, label='Velocidad radial')
            ax2.plot(r['t'], r['a'], color=teal, lw=2, label='Aceleración radial')
            ax2.axhline(0, color='#8394a7', lw=.8)
            ax.set_title('05  ·  Cinemática radial', loc='left', weight='bold')
            style(ax, '', 'Velocidad (m/s)')
            ax.tick_params(labelbottom=False)
            style(ax2, 'Tiempo (min)', 'Aceleración (m/s²)')
            ax.legend(loc='upper right')
            ax2.legend(loc='upper right')
            text = (f'Velocidad: {min(r["v"]):.2f} a {max(r["v"]):.2f} m/s\n'
                    f'Aceleración: {min(r["a"]):.5f} a {max(r["a"]):.5f} m/s² · Ascenso variable.')
        else:
            ax.scatter(r['t'], r['tasa_ruidosa'], s=10, alpha=.12, color='#8394a7',
                       label='Telemetría ruidosa')
            ax.plot(r['t'], r['tasa'], color=orange, lw=2.8, label='Tasa ajustada')
            ax.fill_between(r['t'], r['tasa'], color=orange, alpha=.14,
                            label='Volumen integrado (ajustado)')
            ax.set_ylim(bottom=0)
            ax.set_title('06  ·  Datos transmitidos a Tierra', loc='left', weight='bold')
            style(ax, 'Tiempo (min)', 'Tasa de transferencia (MB/min)')
            ax.legend()
            text = (f'Volumen total ajustado: {r["total_gb"]:.4f} GB  |  {r["total_gb"]*1000:.2f} MB\n'
                    'Área bajo la tasa derivada de la potencia ajustada.')


        result.set_text(text)
        fig.canvas.draw_idle()


    def on_radio_clicked(label):
        draw_current_section()


    def on_slider_changed(value):
        if radio.value_selected == labels[3]:
            draw_current_section()


    radio.on_clicked(on_radio_clicked)
    slider.on_changed(on_slider_changed)
    draw_current_section()
    if show:
        plt.show()
    return fig, radio, slider


# Explicación oral: plt.show abre una única ventana. Devolvemos los widgets
# para poder comprobar su funcionamiento mediante pruebas automáticas.






