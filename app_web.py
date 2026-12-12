import os
import threading
import numpy as np
from flask import Flask, jsonify, render_template_string, request

from robot_core import EstadoSimulacion3GDL, VELOCIDADES

app = Flask(__name__)
lock = threading.Lock()
sim = EstadoSimulacion3GDL()

HTML_PAGE = """
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Brazo 3 GDL - Simulador CI & PID</title>
  <style>
    body { margin: 0; font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; }
    .wrap { max-width: 1120px; margin: 16px auto; padding: 0 12px; display: grid; grid-template-columns: 1.3fr 1fr; gap: 12px; }
    .card { background: #1e293b; border-radius: 8px; padding: 12px; }
    canvas { width: 100%; height: 380px; background: #0f172a; border-radius: 6px; display: block; }
    .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 8px; }
    input, button, select { background: #0f172a; color: #f8fafc; border: 1px solid #334155; border-radius: 5px; padding: 6px 10px; }
    button { cursor: pointer; font-weight: 600; }
    .mono { font-family: monospace; font-size: 13px; color: #a7f3d0; }
    @media (max-width: 820px) { .wrap { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <div class="row mono" id="hud">Cargando...</div>
      <canvas id="escena" width="640" height="380"></canvas>
    </div>
    <div class="card">
      <h3>Cinemática Inversa (X, Y, Z [m])</h3>
      <div class="row">
        <label>X <input id="x" type="number" step="0.05" value="0.45" style="width:72px"></label>
        <label>Y <input id="y" type="number" step="0.05" value="0.20" style="width:72px"></label>
        <label>Z <input id="z" type="number" step="0.05" value="0.55" style="width:72px"></label>
        <label><input id="codo" type="checkbox" checked> Codo arriba</label>
        <button onclick="enviarCI()">Ir</button>
      </div>

      <h3>Presets PID y Velocidad</h3>
      <div class="row">
        <button onclick="setPreset('P')">P</button>
        <button onclick="setPreset('PD')">PD</button>
        <button onclick="setPreset('PID')">PID</button>
        <select id="vel" onchange="setVel()">
          <option value="0.5">0.5x</option>
          <option value="1" selected>1x</option>
          <option value="2">2x</option>
        </select>
        <button onclick="resetSim()">Reset</button>
      </div>
      <div class="mono" id="info"></div>
    </div>
  </div>

<script>
const canvas = document.getElementById("escena");
const ctx = canvas.getContext("2d");
let velActual = 1.0;

function proyectar(pt) {
  const [x, y, z] = pt;
  const az = 0.65, el = 0.42;
  const x1 = x * Math.cos(az) - y * Math.sin(az);
  const y1 = x * Math.sin(az) + y * Math.cos(az);
  const x2 = x1;
  const z2 = z * Math.cos(el) - y1 * Math.sin(el);
  const esc = 240;
  return [canvas.width * 0.5 + x2 * esc, canvas.height * 0.66 - z2 * esc];
}

function dibujar(st) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const pts2d = st.pts.map(proyectar);
  const obj2d = proyectar(st.obj);

  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 6;
  ctx.beginPath();
  pts2d.forEach(([px, py], i) => i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py));
  ctx.stroke();

  pts2d.forEach(([px, py], i) => {
    ctx.fillStyle = i === pts2d.length - 1 ? "#f43f5e" : "#f59e0b";
    ctx.beginPath();
    ctx.arc(px, py, 6, 0, Math.PI * 2);
    ctx.fill();
  });

  ctx.strokeStyle = st.alcanzable ? "#22c55e" : "#facc15";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(obj2d[0], obj2d[1], 8, 0, Math.PI * 2);
  ctx.stroke();

  document.getElementById("hud").textContent =
    `t=${st.t.toFixed(1)}s | Err=${st.dist_mm.toFixed(1)} mm (dX=${st.err_mm[0].toFixed(1)}, dY=${st.err_mm[1].toFixed(1)}, dZ=${st.err_mm[2].toFixed(1)})`;
  document.getElementById("info").textContent =
    `Modo: ${st.modo} | Kp=${st.kp} Ki=${st.ki} Kd=${st.kd}`;
}

async function enviarCI() {
  await fetch("/api/ci", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      x: parseFloat(document.getElementById("x").value),
      y: parseFloat(document.getElementById("y").value),
      z: parseFloat(document.getElementById("z").value),
      codo_arriba: document.getElementById("codo").checked
    })
  });
}

async function setPreset(modo) {
  await fetch("/api/preset", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({modo})
  });
}

function setVel() {
  velActual = parseFloat(document.getElementById("vel").value);
}

async function resetSim() {
  await fetch("/api/reset", {method: "POST"});
}

async function tick() {
  try {
    const res = await fetch(`/api/step?vel=${velActual}`);
    const st = await res.json();
    dibujar(st);
  } catch (e) {}
}

setInterval(tick, 60);
</script>
</body>
</html>
"""


def serializar_estado():
    pts = sim.robot.cinematica_directa(sim.q)
    ef = pts[-1]
    err_mm = (sim.p_obj_efectivo - ef) * 1000.0
    return {
        "t": float(sim.t),
        "pts": pts.tolist(),
        "obj": sim.p_obj_efectivo.tolist(),
        "alcanzable": bool(sim.obj_alcanzable),
        "err_mm": [float(v) for v in err_mm],
        "dist_mm": float(np.linalg.norm(err_mm)),
        "modo": sim.desc_modo,
        "kp": float(sim.kp),
        "ki": float(sim.ki),
        "kd": float(sim.kd),
    }


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/api/step")
def api_step():
    vel = float(request.args.get("vel", 1.0))
    subpasos = VELOCIDADES.get(vel, 5)
    with lock:
        sim.avanzar(subpasos=subpasos, registrar_historial=False)
        data = serializar_estado()
    return jsonify(data)


@app.route("/api/ci", methods=["POST"])
def api_ci():
    body = request.get_json(force=True)
    with lock:
        sim.calcular_ci(
            body.get("x", 0.45),
            body.get("y", 0.20),
            body.get("z", 0.55),
            codo_arriba=body.get("codo_arriba", True),
        )
    return jsonify({"ok": True})


@app.route("/api/preset", methods=["POST"])
def api_preset():
    body = request.get_json(force=True)
    with lock:
        sim.aplicar_preset(body.get("modo", "PID"))
    return jsonify({"ok": True})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    with lock:
        sim.reiniciar()
    return jsonify({"ok": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
