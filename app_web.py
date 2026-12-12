import os
import threading
import numpy as np
from flask import Flask, jsonify, render_template_string, request

from robot_core import EstadoSimulacion3GDL, NOMBRES_EJES, VELOCIDADES

app = Flask(__name__)
lock = threading.Lock()
sim = EstadoSimulacion3GDL()
pausado = False

HTML_PAGE = """
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Brazo 3 GDL - Simulador CI & PID</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f8fafc; }
    .container { max-width: 1240px; margin: 12px auto; padding: 0 12px; display: flex; flex-direction: column; gap: 10px; }
    .top-grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 10px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 10px; }
    .row { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; margin-bottom: 6px; }
    .row:last-child { margin-bottom: 0; }
    h3 { margin: 0 0 6px 0; font-size: 13px; color: #38bdf8; text-transform: uppercase; letter-spacing: 0.4px; }
    label { font-size: 12px; color: #e2e8f0; display: inline-flex; align-items: center; gap: 4px; }
    input[type="number"] {
      width: 68px; background: #0f172a; color: #f8fafc; border: 1px solid #475569;
      border-radius: 5px; padding: 4px 6px; font-family: monospace; font-size: 12px;
    }
    select, button {
      background: #0f172a; color: #f8fafc; border: 1px solid #475569;
      border-radius: 5px; padding: 5px 9px; font-size: 12px; font-weight: 600; cursor: pointer;
    }
    button:hover { background: #334155; }
    .btn-p { color: #f87171; }
    .btn-pd { color: #fbbf24; }
    .btn-pid { color: #4ade80; }
    .mono { font-family: monospace; font-size: 12px; }
    .ok { color: #4ade80; }
    .warn { color: #fbbf24; }
    canvas.escena { width: 100%; height: 340px; background: #0f172a; border-radius: 6px; display: block; }
    canvas.graf { width: 100%; height: 145px; background: #0f172a; border-radius: 6px; display: block; margin-top: 6px; }
    .bottom-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
    .small-note { font-size: 11px; color: #cbd5e1; margin-top: 4px; }
    @media (max-width: 920px) {
      .top-grid, .bottom-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="top-grid">
      <div class="card">
        <div class="row mono" id="hud_top">Iniciando simulación...</div>
        <div class="row mono" id="hud_err">Err XYZ [mm]: --</div>
        <canvas id="escena" class="escena" width="640" height="340"></canvas>
      </div>

      <div class="card">
        <div class="row" style="justify-content: space-between;">
          <div class="row">
            <span style="font-size:12px; font-weight:700;">Eje PID:</span>
            <label><input type="radio" name="eje" value="0" onchange="cambiarEje()"> q1 (Base)</label>
            <label><input type="radio" name="eje" value="1" checked onchange="cambiarEje()"> q2 (Hombro)</label>
            <label><input type="radio" name="eje" value="2" onchange="cambiarEje()"> q3 (Codo)</label>
          </div>
          <span class="mono" style="font-size:11px; color:#94a3b8;">
            <span style="color:#38bdf8;">━ real</span> · <span style="color:#facc15;">┅ ref</span> · <span style="color:#fb923c;">━ torque</span>
          </span>
        </div>
        <canvas id="graf_pos" class="graf" width="560" height="145"></canvas>
        <canvas id="graf_tau" class="graf" width="560" height="145"></canvas>
      </div>
    </div>

    <div class="bottom-grid">
      <div class="card">
        <h3>Cinemática Inversa (X, Y, Z [m])</h3>
        <div class="row">
          <label>X <input id="x" type="number" step="0.05" value="0.45"></label>
          <label>Y <input id="y" type="number" step="0.05" value="0.20"></label>
          <label>Z <input id="z" type="number" step="0.05" value="0.55"></label>
        </div>
        <div class="row">
          <label><input id="codo" type="checkbox" checked onchange="enviarCI()"> Codo arriba</label>
          <button onclick="enviarCI()">Ir a (X,Y,Z)</button>
        </div>
        <div class="mono" id="ci_info">q_inv: --</div>
      </div>

      <div class="card">
        <h3>Consignas [°] y Ganancias PID</h3>
        <div class="row">
          <label>q1 <input id="q1_ref" type="number" step="5" value="24"></label>
          <label>q2 <input id="q2_ref" type="number" step="5" value="45"></label>
          <label>q3 <input id="q3_ref" type="number" step="5" value="-28"></label>
          <button onclick="enviarRefs()">Aplicar</button>
        </div>
        <div class="row">
          <label>Kp <input id="kp" type="number" step="1" value="48"></label>
          <label>Ki <input id="ki" type="number" step="0.5" value="14"></label>
          <label>Kd <input id="kd" type="number" step="0.5" value="9.5"></label>
          <button onclick="enviarGains()">Set PID</button>
        </div>
      </div>

      <div class="card">
        <h3>Presets, Velocidad y Estado</h3>
        <div class="row">
          <button class="btn-p" onclick="setPreset('P')">P</button>
          <button class="btn-pd" onclick="setPreset('PD')">PD</button>
          <button class="btn-pid" onclick="setPreset('PID')">PID</button>
          <label>Vel
            <select id="vel" onchange="setVel()">
              <option value="0.5">0.5x</option>
              <option value="1" selected>1x</option>
              <option value="2">2x</option>
            </select>
          </label>
          <button id="btn_pausa" onclick="togglePausa()">Pausar</button>
          <button onclick="resetSim()">Reset</button>
        </div>
        <div class="small-note" id="modo_desc">--</div>
      </div>
    </div>
  </div>

<script>
const canvas3d = document.getElementById("escena");
const ctx3d = canvas3d.getContext("2d");
const canvasPos = document.getElementById("graf_pos");
const ctxPos = canvasPos.getContext("2d");
const canvasTau = document.getElementById("graf_tau");
const ctxTau = canvasTau.getContext("2d");

let ejeSel = 1;
let velActual = 1.0;
let pausadoLocal = false;

function cambiarEje() {
  const checked = document.querySelector('input[name="eje"]:checked');
  if (checked) ejeSel = parseInt(checked.value, 10);
}

function proyectar(pt) {
  const [x, y, z] = pt;
  const az = 0.66, el = 0.42;
  const x1 = x * Math.cos(az) - y * Math.sin(az);
  const y1 = x * Math.sin(az) + y * Math.cos(az);
  const z2 = z * Math.cos(el) - y1 * Math.sin(el);
  const esc = 240;
  return [canvas3d.width * 0.5 + x1 * esc, canvas3d.height * 0.68 - z2 * esc];
}

function dibujarEscena(st) {
  ctx3d.clearRect(0, 0, canvas3d.width, canvas3d.height);

  // Grilla simple
  ctx3d.strokeStyle = "#1e293b";
  ctx3d.lineWidth = 1;
  for (const g of [-0.6, -0.3, 0, 0.3, 0.6]) {
    const a = proyectar([g, -0.6, 0]);
    const b = proyectar([g, 0.6, 0]);
    ctx3d.beginPath(); ctx3d.moveTo(a[0], a[1]); ctx3d.lineTo(b[0], b[1]); ctx3d.stroke();
    const c = proyectar([-0.6, g, 0]);
    const d = proyectar([0.6, g, 0]);
    ctx3d.beginPath(); ctx3d.moveTo(c[0], c[1]); ctx3d.lineTo(d[0], d[1]); ctx3d.stroke();
  }

  // Eslabones y sombra en piso
  const pts2d = st.pts.map(proyectar);
  const som2d = st.pts.map(([x, y]) => proyectar([x, y, 0]));
  const obj2d = proyectar(st.obj);

  ctx3d.strokeStyle = "#475569";
  ctx3d.setLineDash([4, 4]);
  ctx3d.lineWidth = 1;
  ctx3d.beginPath();
  som2d.forEach(([px, py], i) => i === 0 ? ctx3d.moveTo(px, py) : ctx3d.lineTo(px, py));
  ctx3d.stroke();
  ctx3d.setLineDash([]);

  ctx3d.strokeStyle = "#38bdf8";
  ctx3d.lineWidth = 6;
  ctx3d.beginPath();
  pts2d.forEach(([px, py], i) => i === 0 ? ctx3d.moveTo(px, py) : ctx3d.lineTo(px, py));
  ctx3d.stroke();

  pts2d.forEach(([px, py], i) => {
    ctx3d.fillStyle = i === pts2d.length - 1 ? "#f43f5e" : "#f59e0b";
    ctx3d.beginPath();
    ctx3d.arc(px, py, i === pts2d.length - 1 ? 5 : 7, 0, Math.PI * 2);
    ctx3d.fill();
  });

  // Objetivo XYZ
  const colObj = st.alcanzable ? "#22c55e" : "#facc15";
  ctx3d.strokeStyle = colObj;
  ctx3d.lineWidth = 2;
  ctx3d.beginPath();
  ctx3d.arc(obj2d[0], obj2d[1], 8, 0, Math.PI * 2);
  ctx3d.stroke();

  const ef = st.pts[st.pts.length - 1];
  document.getElementById("hud_top").textContent =
    `t=${st.t.toFixed(1)}s (${velActual}x) | TCP=(${ef[0] >= 0 ? "+" : ""}${ef[0].toFixed(2)}, ${ef[1] >= 0 ? "+" : ""}${ef[1].toFixed(2)}, ${ef[2] >= 0 ? "+" : ""}${ef[2].toFixed(2)})`;

  const elErr = document.getElementById("hud_err");
  elErr.className = "row mono " + (st.dist_mm <= 5.0 ? "ok" : "warn");
  elErr.textContent =
    `Err XYZ [mm]: dX=${st.err_mm[0] >= 0 ? "+" : ""}${st.err_mm[0].toFixed(1)}  dY=${st.err_mm[1] >= 0 ? "+" : ""}${st.err_mm[1].toFixed(1)}  dZ=${st.err_mm[2] >= 0 ? "+" : ""}${st.err_mm[2].toFixed(1)} | Dist=${st.dist_mm.toFixed(1)} mm`;
}

function dibujarCurva(ctx, cnv, tArr, seriesList, yMin, yMax, titulo) {
  ctx.clearRect(0, 0, cnv.width, cnv.height);
  const padL = 42, padR = 10, padT = 20, padB = 18;
  const w = cnv.width - padL - padR;
  const h = cnv.height - padT - padB;

  ctx.fillStyle = "#e2e8f0";
  ctx.font = "11px sans-serif";
  ctx.fillText(titulo, padL, 13);

  ctx.strokeStyle = "#334155";
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, w, h);

  // Línea cero si entra en rango
  if (yMin < 0 && yMax > 0) {
    const y0 = padT + h - ((0 - yMin) / (yMax - yMin)) * h;
    ctx.strokeStyle = "#475569";
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx3d.moveTo?.(0, 0); ctx.moveTo(padL, y0); ctx.lineTo(padL + w, y0); ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.fillStyle = "#94a3b8";
  ctx.font = "10px monospace";
  ctx.fillText(yMax.toFixed(0), 4, padT + 8);
  ctx.fillText(yMin.toFixed(0), 4, padT + h);

  if (tArr.length < 2) return;
  const tMin = tArr[0];
  const tMax = Math.max(tArr[tArr.length - 1], tMin + 0.1);

  for (const s of seriesList) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 1.8;
    ctx.setLineDash(s.dash || []);
    ctx.beginPath();
    for (let i = 0; i < tArr.length; i++) {
      const px = padL + ((tArr[i] - tMin) / (tMax - tMin)) * w;
      const valClamped = Math.max(yMin, Math.min(yMax, s.data[i]));
      const py = padT + h - ((valClamped - yMin) / (yMax - yMin)) * h;
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function actualizarUI(st) {
  dibujarEscena(st);

  const nombres = ["q1 (Base)", "q2 (Hombro)", "q3 (Codo)"];
  const rangosQ = [[-160, 160], [-95, 95], [-145, 145]];
  const [qMin, qMax] = rangosQ[ejeSel];

  dibujarCurva(
    ctxPos, canvasPos, st.t_hist,
    [
      { data: st.q_hist[ejeSel], color: "#38bdf8", width: 2 },
      { data: st.q_ref_hist[ejeSel], color: "#facc15", width: 1.4, dash: [5, 4] }
    ],
    qMin, qMax, `${nombres[ejeSel]} [°] vs Consigna`
  );

  dibujarCurva(
    ctxTau, canvasTau, st.t_hist,
    [{ data: st.tau_hist[ejeSel], color: "#fb923c", width: 1.8 }],
    -85, 85, `Torque ${nombres[ejeSel]} [N·m]`
  );

  const ciEl = document.getElementById("ci_info");
  ciEl.className = "mono " + (st.alcanzable ? "ok" : "warn");
  const qInvDeg = st.q_inv_deg;
  ciEl.textContent =
    `${st.alcanzable ? "OK" : "FUERA DE RANGO (ajustado)"} -> q1=${qInvDeg[0].toFixed(1)}° q2=${qInvDeg[1].toFixed(1)}° q3=${qInvDeg[2].toFixed(1)}°`;

  document.getElementById("modo_desc").textContent =
    `${st.modo} (Kp=${st.kp.toFixed(1)}, Ki=${st.ki.toFixed(1)}, Kd=${st.kd.toFixed(1)})`;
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

async function enviarRefs() {
  await fetch("/api/refs", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      q1_deg: parseFloat(document.getElementById("q1_ref").value),
      q2_deg: parseFloat(document.getElementById("q2_ref").value),
      q3_deg: parseFloat(document.getElementById("q3_ref").value)
    })
  });
}

async function enviarGains() {
  await fetch("/api/gains", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      kp: parseFloat(document.getElementById("kp").value),
      ki: parseFloat(document.getElementById("ki").value),
      kd: parseFloat(document.getElementById("kd").value)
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

async function togglePausa() {
  pausadoLocal = !pausadoLocal;
  document.getElementById("btn_pausa").textContent = pausadoLocal ? "Reanudar" : "Pausar";
  await fetch("/api/pause", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({pausado: pausadoLocal})
  });
}

async function resetSim() {
  await fetch("/api/reset", {method: "POST"});
}

async function tick() {
  try {
    const res = await fetch(`/api/step?vel=${velActual}`);
    const st = await res.json();
    actualizarUI(st);
  } catch (e) {}
}

setInterval(tick, 70);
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
        "q_inv_deg": [float(v) for v in np.degrees(sim.q_ref)],
        "err_mm": [float(v) for v in err_mm],
        "dist_mm": float(np.linalg.norm(err_mm)),
        "modo": sim.desc_modo,
        "kp": float(sim.kp),
        "ki": float(sim.ki),
        "kd": float(sim.kd),
        "t_hist": sim.t_hist,
        "q_hist": sim.q_hist,
        "q_ref_hist": sim.q_ref_hist,
        "tau_hist": sim.tau_hist,
    }


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/api/step")
def api_step():
    vel = float(request.args.get("vel", 1.0))
    subpasos = VELOCIDADES.get(vel, 5)
    with lock:
        if not pausado:
            sim.avanzar(subpasos=subpasos, registrar_historial=True)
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


@app.route("/api/refs", methods=["POST"])
def api_refs():
    body = request.get_json(force=True)
    with lock:
        sim.q_ref = np.radians([
            float(body.get("q1_deg", 24.0)),
            float(body.get("q2_deg", 45.0)),
            float(body.get("q3_deg", -28.0)),
        ])
    return jsonify({"ok": True})


@app.route("/api/gains", methods=["POST"])
def api_gains():
    body = request.get_json(force=True)
    with lock:
        sim.kp = float(body.get("kp", sim.kp))
        sim.ki = float(body.get("ki", sim.ki))
        sim.kd = float(body.get("kd", sim.kd))
        sim.desc_modo = "Personalizado"
    return jsonify({"ok": True})


@app.route("/api/preset", methods=["POST"])
def api_preset():
    body = request.get_json(force=True)
    with lock:
        sim.aplicar_preset(body.get("modo", "PID"))
    return jsonify({"ok": True})


@app.route("/api/pause", methods=["POST"])
def api_pause():
    global pausado
    body = request.get_json(force=True)
    with lock:
        pausado = bool(body.get("pausado", False))
    return jsonify({"ok": True})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    with lock:
        sim.reiniciar()
    return jsonify({"ok": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
