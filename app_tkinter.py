import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from robot_core import (
    EstadoSimulacion3GDL,
    NOMBRES_EJES,
    PRESETS_PID,
    VELOCIDADES,
)


class SimuladorLocalTk:
    def __init__(self, root):
        self.root = root
        self.root.title("Brazo 3 GDL - CI + Presets PID + Error XYZ (Local)")
        self.root.configure(bg="#0f172a")

        self.sim = EstadoSimulacion3GDL()
        self.corriendo = True
        self.velocidad = 1.0
        self.eje_sel = 1
        self.ventana_t = 6.0

        self.azim = np.radians(38.0)
        self.elev = np.radians(24.0)
        self._drag_x = None
        self._drag_y = None
        self.tray_3d = []
        self._tick = 0

        self._armar_ui()
        self._actualizar_texto_ci()
        self._aplicar_estilo_eje()
        self._dibujar_todo(forzar_curvas=True)
        self._bucle()

    def _proyectar(self, puntos_3d, ancho, alto):
        ca, sa = np.cos(self.azim), np.sin(self.azim)
        ce, se = np.cos(self.elev), np.sin(self.elev)

        rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
        re = np.array([[ce, 0.0, se], [0.0, 1.0, 0.0], [-se, 0.0, ce]])
        rot = re @ rz

        p_rot = puntos_3d @ rot.T
        escala = min(ancho, alto) * 0.38
        cx = ancho * 0.5
        cy = alto * 0.62

        x_2d = cx + p_rot[:, 0] * escala
        y_2d = cy - p_rot[:, 2] * escala + p_rot[:, 1] * escala * 0.25
        return np.column_stack((x_2d, y_2d))

    def _armar_ui(self):
        top_frame = tk.Frame(self.root, bg="#0f172a")
        top_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        self.canvas_3d = tk.Canvas(
            top_frame, width=540, height=390, bg="#0f172a",
            highlightthickness=1, highlightbackground="#1e293b"
        )
        self.canvas_3d.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        self.canvas_3d.bind("<ButtonPress-1>", self._on_mouse_down)
        self.canvas_3d.bind("<B1-Motion>", self._on_mouse_drag)

        right_frame = tk.Frame(top_frame, bg="#0f172a")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        sel_bar = tk.Frame(right_frame, bg="#1e293b", padx=6, pady=4)
        sel_bar.pack(fill=tk.X, pady=(0, 4))

        tk.Label(
            sel_bar, text="Eje PID:", bg="#1e293b", fg="#e2e8f0", font=("Segoe UI", 8, "bold")
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.var_eje = tk.IntVar(value=self.eje_sel)
        for idx, (etiqueta, _) in NOMBRES_EJES.items():
            tk.Radiobutton(
                sel_bar, text=etiqueta, variable=self.var_eje, value=idx,
                bg="#1e293b", fg="#f8fafc", selectcolor="#0f172a", activebackground="#1e293b",
                font=("Segoe UI", 8, "bold"), command=self._on_cambiar_eje
            ).pack(side=tk.LEFT, padx=4)

        plt.style.use("dark_background")
        self.fig, (self.ax_pos, self.ax_tau) = plt.subplots(2, 1, figsize=(4.6, 3.8), facecolor="#0f172a")
        self.fig.subplots_adjust(left=0.16, right=0.96, top=0.89, bottom=0.14, hspace=0.44)

        self.ax_pos.set_facecolor("#1e293b")
        self.ax_pos.set_xlim(0, self.ventana_t)
        self.ax_pos.tick_params(labelsize=8)
        self.curva_q, = self.ax_pos.plot(self.sim.t_hist, self.sim.q_hist[self.eje_sel], color="#38bdf8", lw=1.8, label="real")
        self.curva_q_ref, = self.ax_pos.plot(
            self.sim.t_hist, self.sim.q_ref_hist[self.eje_sel], color="#facc15", lw=1.3, ls="--", label="consigna"
        )
        self.ax_pos.legend(loc="upper right", fontsize=7)

        self.ax_tau.set_facecolor("#1e293b")
        self.ax_tau.set_xlabel("Tiempo [s]", fontsize=8)
        self.ax_tau.set_ylim(-85, 85)
        self.ax_tau.set_xlim(0, self.ventana_t)
        self.ax_tau.tick_params(labelsize=8)
        self.curva_tau, = self.ax_tau.plot(self.sim.t_hist, self.sim.tau_hist[self.eje_sel], color="#f97316", lw=1.5)

        self.mpl_canvas = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.mpl_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        panel_inf = tk.Frame(self.root, bg="#1e293b", padx=8, pady=6)
        panel_inf.pack(fill=tk.X, padx=8, pady=(0, 8))

        ci_box = tk.LabelFrame(
            panel_inf, text="Cinemática Inversa (X, Y, Z [m])", bg="#1e293b", fg="#38bdf8",
            font=("Segoe UI", 8, "bold"), padx=6, pady=4
        )
        ci_box.grid(row=0, column=0, rowspan=3, padx=(0, 10), sticky="ns")

        self.xyz_vars = {}
        for idx, (eje, val) in enumerate(zip(("x", "y", "z"), self.sim.obj_xyz)):
            tk.Label(ci_box, text=f"{eje.upper()}:", bg="#1e293b", fg="#e2e8f0", font=("Consolas", 9)).grid(
                row=0, column=idx * 2, padx=(2, 1)
            )
            var = tk.StringVar(value=f"{val:.2f}")
            entry = tk.Entry(
                ci_box, textvariable=var, width=6, font=("Consolas", 9),
                bg="#0f172a", fg="#f8fafc", insertbackground="#f8fafc"
            )
            entry.grid(row=0, column=idx * 2 + 1, padx=(0, 6))
            entry.bind("<Return>", lambda _e: self._recalcular_ci())
            self.xyz_vars[eje] = var

        self.var_codo = tk.BooleanVar(value=True)
        tk.Checkbutton(
            ci_box, text="Codo arriba", variable=self.var_codo,
            bg="#1e293b", fg="#e2e8f0", selectcolor="#0f172a", activebackground="#1e293b",
            font=("Segoe UI", 8), command=self._recalcular_ci
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 0))

        tk.Button(
            ci_box, text="Ir a (X,Y,Z)", font=("Segoe UI", 8, "bold"),
            command=self._recalcular_ci
        ).grid(row=1, column=3, columnspan=3, sticky="e", pady=(4, 0))

        self.lbl_ci_info = tk.Label(
            ci_box, text="q_inv: --", bg="#1e293b", fg="#a7f3d0", font=("Consolas", 8)
        )
        self.lbl_ci_info.grid(row=2, column=0, columnspan=6, sticky="w", pady=(3, 0))

        self.sliders = {}
        self.lbl_vals = {}
        specs = [
            ("q1_ref", "q1 ref [°]", -150, 150, np.degrees(self.sim.q_ref[0]), 0, 1, "{:5.1f}"),
            ("q2_ref", "q2 ref [°]", -85, 85, np.degrees(self.sim.q_ref[1]), 1, 1, "{:5.1f}"),
            ("q3_ref", "q3 ref [°]", -135, 135, np.degrees(self.sim.q_ref[2]), 2, 1, "{:5.1f}"),
            ("kp", "Kp", 0, 100, self.sim.kp, 0, 4, "{:4.1f}"),
            ("ki", "Ki", 0, 35, self.sim.ki, 1, 4, "{:4.1f}"),
            ("kd", "Kd", 0, 25, self.sim.kd, 2, 4, "{:4.1f}"),
        ]

        for key, texto, vmin, vmax, val_ini, fila, col, fmt in specs:
            tk.Label(panel_inf, text=texto, bg="#1e293b", fg="#e2e8f0", font=("Segoe UI", 8)).grid(
                row=fila, column=col, sticky="w", padx=(4, 2)
            )
            var = tk.DoubleVar(value=val_ini)
            lbl_v = tk.Label(
                panel_inf, text=fmt.format(val_ini), width=5, bg="#1e293b", fg="#38bdf8", font=("Consolas", 8)
            )
            lbl_v.grid(row=fila, column=col + 2, padx=(2, 8))

            scale = ttk.Scale(
                panel_inf, from_=vmin, to=vmax, variable=var, orient=tk.HORIZONTAL, length=100,
                command=lambda v, l=lbl_v, f=fmt: l.config(text=f.format(float(v)))
            )
            scale.grid(row=fila, column=col + 1, padx=2, pady=1)
            self.sliders[key] = var
            self.lbl_vals[key] = (lbl_v, fmt)

        presets_box = tk.LabelFrame(
            panel_inf, text="Presets & Velocidad", bg="#1e293b", fg="#facc15",
            font=("Segoe UI", 8, "bold"), padx=6, pady=4
        )
        presets_box.grid(row=0, column=7, rowspan=3, padx=(4, 6), sticky="ns")

        row_p = tk.Frame(presets_box, bg="#1e293b")
        row_p.pack(fill=tk.X)
        for modo, color_btn in (("P", "#ef4444"), ("PD", "#f59e0b"), ("PID", "#22c55e")):
            tk.Button(
                row_p, text=modo, width=5, font=("Segoe UI", 8, "bold"),
                bg="#0f172a", fg=color_btn, activebackground="#334155", activeforeground=color_btn,
                command=lambda m=modo: self._aplicar_preset(m)
            ).pack(side=tk.LEFT, padx=2)

        row_v = tk.Frame(presets_box, bg="#1e293b")
        row_v.pack(fill=tk.X, pady=(4, 0))
        tk.Label(
            row_v, text="Vel:", bg="#1e293b", fg="#cbd5e1", font=("Segoe UI", 8, "bold")
        ).pack(side=tk.LEFT, padx=(2, 4))

        self.vel_btns = {}
        for vel in (0.5, 1.0, 2.0):
            btn = tk.Button(
                row_v, text=f"{vel:g}x", width=4, font=("Segoe UI", 8, "bold"),
                command=lambda v=vel: self._set_velocidad(v)
            )
            btn.pack(side=tk.LEFT, padx=1)
            self.vel_btns[vel] = btn
        self._resaltar_velocidad()

        self.lbl_modo = tk.Label(
            presets_box, text=self.sim.desc_modo, bg="#1e293b", fg="#cbd5e1",
            font=("Segoe UI", 7), wraplength=190, justify="left"
        )
        self.lbl_modo.pack(anchor="w", pady=(4, 0))

        btns = tk.Frame(panel_inf, bg="#1e293b")
        btns.grid(row=0, column=8, rowspan=3, padx=4)
        self.btn_pausa = tk.Button(btns, text="Pausar", width=9, command=self._toggle_pausa)
        self.btn_pausa.pack(pady=2)
        tk.Button(btns, text="Reset", width=9, command=self._reset).pack(pady=2)

    def _resaltar_velocidad(self):
        for vel, btn in self.vel_btns.items():
            if abs(vel - self.velocidad) < 1e-6:
                btn.config(bg="#38bdf8", fg="#0f172a")
            else:
                btn.config(bg="#0f172a", fg="#e2e8f0")

    def _set_velocidad(self, vel):
        self.velocidad = vel
        self._resaltar_velocidad()

    def _set_slider(self, key, valor):
        self.sliders[key].set(valor)
        lbl, fmt = self.lbl_vals[key]
        lbl.config(text=fmt.format(valor))

    def _aplicar_preset(self, modo):
        self.sim.aplicar_preset(modo)
        self._set_slider("kp", self.sim.kp)
        self._set_slider("ki", self.sim.ki)
        self._set_slider("kd", self.sim.kd)
        self.lbl_modo.config(text=self.sim.desc_modo)

    def _aplicar_estilo_eje(self):
        nombre, ylim_q = NOMBRES_EJES[self.eje_sel]
        self.ax_pos.set_title(f"{nombre} [deg] vs Consigna", fontsize=9, color="#e2e8f0")
        self.ax_pos.set_ylim(ylim_q[0], ylim_q[1])
        self.ax_tau.set_title(f"Torque {nombre} [N·m]", fontsize=9, color="#e2e8f0")

    def _on_cambiar_eje(self):
        self.eje_sel = self.var_eje.get()
        self._aplicar_estilo_eje()
        self._dibujar_curvas()

    def _leer_xyz(self):
        try:
            x = float(self.xyz_vars["x"].get().replace(",", "."))
            y = float(self.xyz_vars["y"].get().replace(",", "."))
            z = float(self.xyz_vars["z"].get().replace(",", "."))
            return np.array([x, y, z], dtype=float)
        except ValueError:
            return self.sim.obj_xyz.copy()

    def _actualizar_texto_ci(self):
        deg = np.degrees(self.sim.q_ref)
        estado_txt = "OK" if self.sim.obj_alcanzable else "FUERA DE RANGO (ajustado)"
        self.lbl_ci_info.config(
            text=f"{estado_txt} -> q1={deg[0]:5.1f}° q2={deg[1]:5.1f}° q3={deg[2]:5.1f}°",
            fg="#a7f3d0" if self.sim.obj_alcanzable else "#fbbf24",
        )

    def _recalcular_ci(self):
        xyz = self._leer_xyz()
        q_sol, _, _ = self.sim.calcular_ci(xyz[0], xyz[1], xyz[2], codo_arriba=self.var_codo.get())
        deg = np.degrees(q_sol)
        self._actualizar_texto_ci()
        self._set_slider("q1_ref", float(np.clip(deg[0], -150, 150)))
        self._set_slider("q2_ref", float(np.clip(deg[1], -85, 85)))
        self._set_slider("q3_ref", float(np.clip(deg[2], -135, 135)))
        if not self.corriendo:
            self._dibujar_3d()

    def _on_mouse_down(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_mouse_drag(self, event):
        if self._drag_x is None or self._drag_y is None:
            return
        dx = event.x - self._drag_x
        dy = event.y - self._drag_y
        self._drag_x = event.x
        self._drag_y = event.y

        self.azim += dx * 0.01
        self.elev = np.clip(self.elev + dy * 0.01, -0.3, np.pi / 2.2)
        if not self.corriendo:
            self._dibujar_3d()

    def _toggle_pausa(self):
        self.corriendo = not self.corriendo
        self.btn_pausa.config(text="Reanudar" if not self.corriendo else "Pausar")

    def _reset(self):
        self.sim.reiniciar()
        self._set_slider("kp", self.sim.kp)
        self._set_slider("ki", self.sim.ki)
        self._set_slider("kd", self.sim.kd)
        self.lbl_modo.config(text=self.sim.desc_modo)
        self._actualizar_texto_ci()
        self.tray_3d.clear()
        self._dibujar_todo(forzar_curvas=True)

    def _paso_fisica(self):
        self.sim.q_ref = np.radians([
            self.sliders["q1_ref"].get(),
            self.sliders["q2_ref"].get(),
            self.sliders["q3_ref"].get(),
        ])
        self.sim.kp = self.sliders["kp"].get()
        self.sim.ki = self.sliders["ki"].get()
        self.sim.kd = self.sliders["kd"].get()

        subpasos = VELOCIDADES.get(self.velocidad, 5)
        pts = self.sim.avanzar(subpasos=subpasos, registrar_historial=True)

        if self._tick % 2 == 0:
            self.tray_3d.append(pts[-1].copy())
            if len(self.tray_3d) > 70:
                self.tray_3d.pop(0)

    def _dibujar_3d(self):
        c = self.canvas_3d
        ancho = max(c.winfo_width(), 200)
        alto = max(c.winfo_height(), 200)
        c.delete("all")

        for g in (-0.8, -0.4, 0.0, 0.4, 0.8):
            seg_x = self._proyectar(np.array([[g, -0.8, 0.0], [g, 0.8, 0.0]]), ancho, alto)
            seg_y = self._proyectar(np.array([[-0.8, g, 0.0], [0.8, g, 0.0]]), ancho, alto)
            c.create_line(seg_x[0, 0], seg_x[0, 1], seg_x[1, 0], seg_x[1, 1], fill="#1e293b", width=1)
            c.create_line(seg_y[0, 0], seg_y[0, 1], seg_y[1, 0], seg_y[1, 1], fill="#1e293b", width=1)

        ejes = self._proyectar(
            np.array([[0.0, 0.0, 0.0], [0.35, 0.0, 0.0], [0.0, 0.35, 0.0], [0.0, 0.0, 0.35]]),
            ancho, alto,
        )
        c.create_line(ejes[0, 0], ejes[0, 1], ejes[1, 0], ejes[1, 1], fill="#ef4444", width=2)
        c.create_line(ejes[0, 0], ejes[0, 1], ejes[2, 0], ejes[2, 1], fill="#22c55e", width=2)
        c.create_line(ejes[0, 0], ejes[0, 1], ejes[3, 0], ejes[3, 1], fill="#60a5fa", width=2)

        p_obj_2d = self._proyectar(self.sim.p_obj_efectivo.reshape(1, 3), ancho, alto)[0]
        p_obj_sombra_2d = self._proyectar(
            np.array([[self.sim.p_obj_efectivo[0], self.sim.p_obj_efectivo[1], 0.0]]), ancho, alto
        )[0]
        color_obj = "#22c55e" if self.sim.obj_alcanzable else "#facc15"

        c.create_line(
            p_obj_2d[0], p_obj_2d[1], p_obj_sombra_2d[0], p_obj_sombra_2d[1],
            fill=color_obj, dash=(2, 3), width=1
        )
        c.create_oval(
            p_obj_sombra_2d[0] - 3, p_obj_sombra_2d[1] - 3,
            p_obj_sombra_2d[0] + 3, p_obj_sombra_2d[1] + 3,
            outline=color_obj, width=1
        )
        r_obj = 8
        c.create_oval(
            p_obj_2d[0] - r_obj, p_obj_2d[1] - r_obj,
            p_obj_2d[0] + r_obj, p_obj_2d[1] + r_obj,
            outline=color_obj, width=2
        )
        c.create_line(p_obj_2d[0] - 11, p_obj_2d[1], p_obj_2d[0] + 11, p_obj_2d[1], fill=color_obj, width=1.5)
        c.create_line(p_obj_2d[0], p_obj_2d[1] - 11, p_obj_2d[0], p_obj_2d[1] + 11, fill=color_obj, width=1.5)

        pts = self.sim.robot.cinematica_directa(self.sim.q)
        p2d = self._proyectar(pts, ancho, alto)

        sombra_3d = pts.copy()
        sombra_3d[:, 2] = 0.0
        s2d = self._proyectar(sombra_3d, ancho, alto)
        for i in range(len(s2d) - 1):
            c.create_line(s2d[i, 0], s2d[i, 1], s2d[i + 1, 0], s2d[i + 1, 1], fill="#475569", dash=(3, 3), width=1)

        if len(self.tray_3d) > 1:
            t2d = self._proyectar(np.array(self.tray_3d), ancho, alto)
            c.create_line(*t2d.flatten().tolist(), fill="#22c55e", width=2)

        for i in range(len(p2d) - 1):
            c.create_line(p2d[i, 0], p2d[i, 1], p2d[i + 1, 0], p2d[i + 1, 1], fill="#38bdf8", width=6)

        for i, (x, y) in enumerate(p2d):
            r = 7 if i < len(p2d) - 1 else 5
            color = "#f59e0b" if i < len(p2d) - 1 else "#f43f5e"
            c.create_oval(x - r, y - r, x + r, y + r, fill=color, outline="#0f172a", width=1.5)

        ef = pts[-1]
        err_mm = (self.sim.p_obj_efectivo - ef) * 1000.0
        dist_mm = float(np.linalg.norm(err_mm))
        color_err = "#4ade80" if dist_mm <= 5.0 else "#fbbf24"

        c.create_text(
            12, 14, anchor="nw", fill="#cbd5e1", font=("Consolas", 9),
            text=(
                f"t={self.sim.t:4.1f}s ({self.velocidad:g}x) | "
                f"TCP=({ef[0]:+.2f}, {ef[1]:+.2f}, {ef[2]:+.2f}) | Arrastre: rotar"
            )
        )
        c.create_text(
            12, 32, anchor="nw", fill=color_err, font=("Consolas", 9, "bold"),
            text=(
                f"Err XYZ [mm]: dX={err_mm[0]:+6.1f}  dY={err_mm[1]:+6.1f}  dZ={err_mm[2]:+6.1f} "
                f"| Dist={dist_mm:5.1f} mm"
            )
        )

    def _dibujar_curvas(self):
        idx = self.eje_sel
        self.curva_q.set_data(self.sim.t_hist, self.sim.q_hist[idx])
        self.curva_q_ref.set_data(self.sim.t_hist, self.sim.q_ref_hist[idx])
        self.curva_tau.set_data(self.sim.t_hist, self.sim.tau_hist[idx])

        if self.sim.t > self.ventana_t:
            x_min = self.sim.t - self.ventana_t
            self.ax_pos.set_xlim(x_min, self.sim.t)
            self.ax_tau.set_xlim(x_min, self.sim.t)
        else:
            self.ax_pos.set_xlim(0, self.ventana_t)
            self.ax_tau.set_xlim(0, self.ventana_t)

        self.mpl_canvas.draw_idle()

    def _dibujar_todo(self, forzar_curvas=False):
        self._dibujar_3d()
        if forzar_curvas or self._tick % 2 == 0:
            self._dibujar_curvas()

    def _bucle(self):
        if self.corriendo:
            self._tick += 1
            self._paso_fisica()
            self._dibujar_todo()
        self.root.after(40, self._bucle)


if __name__ == "__main__":
    root = tk.Tk()
    app = SimuladorLocalTk(root)
    root.mainloop()
