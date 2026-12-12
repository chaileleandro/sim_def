import numpy as np


NOMBRES_EJES = {
    0: ("q1 (Base)", [-160.0, 160.0]),
    1: ("q2 (Hombro)", [-95.0, 95.0]),
    2: ("q3 (Codo)", [-145.0, 145.0]),
}

PRESETS_PID = {
    "P": (55.0, 0.0, 0.0, "Solo P: rápido, con sobrepaso y oscilación"),
    "PD": (48.0, 0.0, 9.5, "PD: amortiguado, con error estacionario por gravedad"),
    "PID": (48.0, 14.0, 9.5, "PID: estable y sin error estacionario"),
}

VELOCIDADES = {
    0.5: 2,
    1.0: 5,
    2.0: 10,
}


class BrazoAntropomorfico3GDL:
    """Cinemática directa, cinemática inversa 3D y dinámica simplificada."""

    def __init__(self, l0=0.20, l1=0.50, l2=0.40):
        self.l0 = float(l0)
        self.l1 = float(l1)
        self.l2 = float(l2)
        self.J = np.array([0.10, 0.15, 0.10], dtype=float)
        self.b = np.array([0.40, 0.50, 0.30], dtype=float)
        self.g = 10.0
        self.m1 = 2.0
        self.m2 = 1.0
        self.q_min = np.array([-np.pi, -np.pi / 2, -2.4], dtype=float)
        self.q_max = np.array([np.pi, np.pi / 2, 2.4], dtype=float)

    def cinematica_directa(self, q):
        q1, q2, q3 = np.asarray(q, dtype=float)
        r1 = self.l1 * np.cos(q2)
        z1 = self.l0 + self.l1 * np.sin(q2)
        r2 = r1 + self.l2 * np.cos(q2 + q3)
        z2 = z1 + self.l2 * np.sin(q2 + q3)
        c1, s1 = np.cos(q1), np.sin(q1)

        return np.vstack((
            [0.0, 0.0, 0.0],
            [0.0, 0.0, self.l0],
            [r1 * c1, r1 * s1, z1],
            [r2 * c1, r2 * s1, z2],
        ))

    def cinematica_inversa(self, x, y, z, codo_arriba=True):
        """
        Devuelve (q_sol, dentro_alcance, p_objetivo_efectivo).
        Si (x, y, z) excede el alcance, proyecta al borde alcanzable e informa dentro_alcance=False.
        """
        r_des = np.hypot(x, y)
        dz_des = z - self.l0

        r_max = self.l1 + self.l2 - 1e-4
        r_min = abs(self.l1 - self.l2) + 1e-4
        dist = np.hypot(r_des, dz_des)

        dentro_alcance = True
        if dist < 1e-6:
            r_ef, dz_ef = r_min, 0.0
            dentro_alcance = False
        elif dist > r_max:
            escala = r_max / dist
            r_ef, dz_ef = r_des * escala, dz_des * escala
            dentro_alcance = False
        elif dist < r_min:
            escala = r_min / dist
            r_ef, dz_ef = r_des * escala, dz_des * escala
            dentro_alcance = False
        else:
            r_ef, dz_ef = r_des, dz_des

        q1 = np.arctan2(y, x) if np.hypot(x, y) > 1e-6 else 0.0

        d2 = r_ef ** 2 + dz_ef ** 2
        cos_q3 = np.clip((d2 - self.l1 ** 2 - self.l2 ** 2) / (2.0 * self.l1 * self.l2), -1.0, 1.0)
        sin_abs = np.sqrt(max(0.0, 1.0 - cos_q3 ** 2))

        if codo_arriba:
            q3 = -np.arccos(cos_q3)
            sin_q3 = -sin_abs
        else:
            q3 = np.arccos(cos_q3)
            sin_q3 = sin_abs

        k1 = self.l1 + self.l2 * cos_q3
        k2 = self.l2 * sin_q3
        q2 = np.arctan2(dz_ef, r_ef) - np.arctan2(k2, k1)

        q_sol = np.clip(np.array([q1, q2, q3]), self.q_min, self.q_max)

        if np.hypot(x, y) > 1e-6:
            ang_xy = np.arctan2(y, x)
            p_obj = np.array([r_ef * np.cos(ang_xy), r_ef * np.sin(ang_xy), self.l0 + dz_ef])
        else:
            p_obj = np.array([r_ef, 0.0, self.l0 + dz_ef])

        return q_sol, dentro_alcance, p_obj

    def par_gravedad(self, q):
        _, q2, q3 = np.asarray(q, dtype=float)
        tau_g2 = self.g * (
            (self.m1 * 0.5 * self.l1 + self.m2 * self.l1) * np.cos(q2)
            + self.m2 * 0.5 * self.l2 * np.cos(q2 + q3)
        )
        tau_g3 = self.g * (self.m2 * 0.5 * self.l2 * np.cos(q2 + q3))
        return np.array([0.0, tau_g2, tau_g3], dtype=float)

    def paso_dinamico(self, q, dq, tau, dt):
        tau_g = self.par_gravedad(q)
        ddq = (tau - self.b * dq - tau_g) / self.J
        dq_next = dq + ddq * dt
        q_next = q + dq_next * dt
        return np.clip(q_next, self.q_min, self.q_max), dq_next


class EstadoSimulacion3GDL:
    """Mantiene el estado de planta, lazo PID e historial."""

    def __init__(self, robot=None, dt=0.01, max_hist=120):
        self.robot = robot if robot is not None else BrazoAntropomorfico3GDL()
        self.dt = float(dt)
        self.max_hist = int(max_hist)
        self.q_ref_inicial = np.array([0.6, 0.8, -0.5], dtype=float)
        self.reiniciar()

    def reiniciar(self):
        self.t = 0.0
        self.q = np.array([0.2, 0.4, -0.3], dtype=float)
        self.dq = np.zeros(3, dtype=float)
        self.q_ref = self.q_ref_inicial.copy()
        self.tau_actual = np.zeros(3, dtype=float)

        p_ini = self.robot.cinematica_directa(self.q_ref)[-1]
        self.obj_xyz = p_ini.copy()
        self.p_obj_efectivo = p_ini.copy()
        self.obj_alcanzable = True
        self.codo_arriba = True

        self.kp, self.ki, self.kd, self.desc_modo = PRESETS_PID["PID"]
        self.integral_e = np.zeros(3, dtype=float)
        self.prev_e = np.zeros(3, dtype=float)

        self.t_hist = [0.0]
        self.q_hist = [[float(np.degrees(self.q[i]))] for i in range(3)]
        self.q_ref_hist = [[float(np.degrees(self.q_ref[i]))] for i in range(3)]
        self.tau_hist = [[0.0] for _ in range(3)]

    def aplicar_preset(self, modo):
        if modo in PRESETS_PID:
            self.kp, self.ki, self.kd, self.desc_modo = PRESETS_PID[modo]
            self.integral_e = np.zeros(3, dtype=float)
            self.prev_e = np.zeros(3, dtype=float)

    def calcular_ci(self, x, y, z, codo_arriba=True):
        self.obj_xyz = np.array([float(x), float(y), float(z)], dtype=float)
        self.codo_arriba = bool(codo_arriba)
        q_sol, dentro, p_obj = self.robot.cinematica_inversa(
            self.obj_xyz[0], self.obj_xyz[1], self.obj_xyz[2], codo_arriba=self.codo_arriba
        )
        self.obj_alcanzable = bool(dentro)
        self.p_obj_efectivo = p_obj
        self.q_ref = q_sol.copy()
        return q_sol, self.obj_alcanzable, p_obj

    def avanzar(self, subpasos=5, registrar_historial=True):
        tau = np.zeros(3, dtype=float)
        for _ in range(int(subpasos)):
            error = self.q_ref - self.q
            self.integral_e = np.clip(self.integral_e + error * self.dt, -15.0, 15.0)
            deriv_e = (error - self.prev_e) / self.dt
            self.prev_e = error

            tau = self.kp * error + self.ki * self.integral_e + self.kd * deriv_e
            tau = np.clip(tau, -80.0, 80.0)
            self.q, self.dq = self.robot.paso_dinamico(self.q, self.dq, tau, self.dt)
            self.t += self.dt

        self.tau_actual = tau.copy()
        pts = self.robot.cinematica_directa(self.q)

        if registrar_historial:
            self.t_hist.append(float(self.t))
            q_deg = np.degrees(self.q)
            q_ref_deg = np.degrees(self.q_ref)
            for i in range(3):
                self.q_hist[i].append(float(q_deg[i]))
                self.q_ref_hist[i].append(float(q_ref_deg[i]))
                self.tau_hist[i].append(float(tau[i]))

            if len(self.t_hist) > self.max_hist:
                self.t_hist.pop(0)
                for i in range(3):
                    self.q_hist[i].pop(0)
                    self.q_ref_hist[i].pop(0)
                    self.tau_hist[i].pop(0)

        return pts
