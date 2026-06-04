"""
src/web/dashboard.py
--------------------
Live telemetry web dashboard — zero extra dependencies (stdlib only).

Serves a single-page app at  http://localhost:<port>
Pushes telemetry to the browser via Server-Sent Events (SSE) at 2 Hz.

Usage
-----
    server = DashboardServer(port=8765)
    server.start()

    # inside the tracking loop:
    server.update(telemetry_monitor.snapshot)

    server.stop()
"""

from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Optional

from src.drone.telemetry import TelemetrySnapshot

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared in-memory telemetry state (asyncio ↔ HTTP handler thread safe)
# ---------------------------------------------------------------------------


class _State:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict = {
            "lat": 0.0,
            "lon": 0.0,
            "alt": 0.0,
            "battery": 1.0,
            "armed": False,
            "heading": 0.0,
            "flight_mode": "UNKNOWN",
            "gps_fix": 0,
            "gps_sats": 0,
            "vn": 0.0,
            "ve": 0.0,
            "vd": 0.0,
            "connected": False,
        }

    def update(self, snap: TelemetrySnapshot) -> None:
        with self._lock:
            self._data.update(
                lat=snap.position_lat,
                lon=snap.position_lon,
                alt=round(snap.position_alt_m, 1),
                battery=round(snap.battery_remaining, 3),
                armed=snap.is_armed,
                heading=round(snap.heading_deg, 1),
                flight_mode=snap.flight_mode,
                gps_fix=snap.gps_fix_type,
                gps_sats=snap.gps_num_satellites,
                vn=round(snap.velocity_n, 2),
                ve=round(snap.velocity_e, 2),
                vd=round(snap.velocity_d, 2),
                connected=snap.timestamp > 0.0,
            )

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._data)


_state = _State()

# ---------------------------------------------------------------------------
# Dashboard HTML (self-contained, no build step)
# ---------------------------------------------------------------------------

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>OpenDrone — Live Dashboard</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:'Segoe UI',system-ui,sans-serif;background:#0d1117;color:#e6edf3;height:100vh;display:flex;flex-direction:column}
  header{background:#161b22;border-bottom:1px solid #30363d;padding:10px 20px;display:flex;align-items:center;gap:12px;flex-shrink:0}
  header h1{font-size:1.1rem;font-weight:600;letter-spacing:.02em}
  #conn-dot{width:10px;height:10px;border-radius:50%;background:#f85149;transition:background .4s}
  #conn-dot.ok{background:#3fb950}
  #armed-badge{font-size:.72rem;font-weight:700;padding:2px 8px;border-radius:4px;background:#21262d;border:1px solid #30363d;letter-spacing:.05em}
  #armed-badge.armed{background:#1a3a1a;border-color:#3fb950;color:#3fb950}
  #armed-badge.disarmed{color:#8b949e}
  main{display:flex;flex:1;overflow:hidden}
  #map{flex:1;z-index:0}
  aside{width:260px;background:#161b22;border-left:1px solid #30363d;display:flex;flex-direction:column;overflow-y:auto;flex-shrink:0}
  .panel{padding:14px 16px;border-bottom:1px solid #21262d}
  .panel h2{font-size:.7rem;text-transform:uppercase;letter-spacing:.1em;color:#8b949e;margin-bottom:10px}
  .row{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px}
  .label{font-size:.78rem;color:#8b949e}
  .value{font-size:1rem;font-weight:600;font-variant-numeric:tabular-nums}
  .value.warn{color:#d29922}
  .value.crit{color:#f85149}
  #battery-bar{width:100%;height:6px;background:#21262d;border-radius:3px;margin-top:4px;overflow:hidden}
  #battery-fill{height:100%;width:100%;background:#3fb950;border-radius:3px;transition:width .5s,background .5s}
  #mode-badge{display:inline-block;font-size:.8rem;font-weight:600;padding:3px 10px;border-radius:4px;background:#21262d;border:1px solid #30363d;margin-top:4px}
  .gps-dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:4px;background:#f85149}
  .gps-dot.fix3{background:#3fb950}
  .gps-dot.fix2{background:#d29922}
  .speed-grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px;margin-top:4px}
  .speed-cell{background:#21262d;border-radius:4px;padding:6px;text-align:center}
  .speed-cell .slabel{font-size:.65rem;color:#8b949e;display:block}
  .speed-cell .sval{font-size:.9rem;font-weight:600;font-variant-numeric:tabular-nums}
  footer{padding:8px 16px;font-size:.7rem;color:#484f58;border-top:1px solid #21262d;text-align:center;flex-shrink:0}
</style>
</head>
<body>
<header>
  <span id="conn-dot"></span>
  <h1>OpenDrone &mdash; Live Dashboard</h1>
  <span id="armed-badge" class="disarmed">DISARMED</span>
  <span style="margin-left:auto;font-size:.75rem;color:#8b949e" id="ts">--</span>
</header>
<main>
  <div id="map"></div>
  <aside>
    <div class="panel">
      <h2>Position</h2>
      <div class="row"><span class="label">Latitude</span><span class="value" id="lat">--</span></div>
      <div class="row"><span class="label">Longitude</span><span class="value" id="lon">--</span></div>
      <div class="row"><span class="label">Altitude (AGL)</span><span class="value" id="alt">-- m</span></div>
      <div class="row"><span class="label">Heading</span><span class="value" id="hdg">-- °</span></div>
    </div>
    <div class="panel">
      <h2>Battery</h2>
      <div class="row"><span class="label">Remaining</span><span class="value" id="bat">--%</span></div>
      <div id="battery-bar"><div id="battery-fill"></div></div>
    </div>
    <div class="panel">
      <h2>Flight Mode</h2>
      <span id="mode-badge">--</span>
    </div>
    <div class="panel">
      <h2>GPS</h2>
      <div class="row">
        <span class="label"><span class="gps-dot" id="gps-dot"></span>Fix Type</span>
        <span class="value" id="gps-fix">--</span>
      </div>
      <div class="row"><span class="label">Satellites</span><span class="value" id="gps-sats">--</span></div>
    </div>
    <div class="panel">
      <h2>Velocity (NED, m/s)</h2>
      <div class="speed-grid">
        <div class="speed-cell"><span class="slabel">North</span><span class="sval" id="vn">--</span></div>
        <div class="speed-cell"><span class="slabel">East</span><span class="sval" id="ve">--</span></div>
        <div class="speed-cell"><span class="slabel">Down</span><span class="sval" id="vd">--</span></div>
      </div>
    </div>
  </aside>
</main>
<footer>OpenDrone &bull; telemetry refreshes at 2 Hz via SSE</footer>

<script>
const GPS_FIX = ['No Fix','No Fix','2D Fix','3D Fix','DGPS','RTK Float','RTK Fixed'];

// ── Map setup ──────────────────────────────────────────────────────────────
const map = L.map('map', {zoomControl: true}).setView([0, 0], 2);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
  attribution: '© OpenStreetMap contributors', maxZoom: 21
}).addTo(map);

const droneIcon = L.divIcon({
  html: `<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36">
    <circle cx="18" cy="18" r="16" fill="#1a6eff" fill-opacity=".25" stroke="#1a6eff" stroke-width="1.5"/>
    <circle cx="18" cy="18" r="5" fill="#1a6eff"/>
    <line x1="18" y1="2"  x2="18" y2="10" stroke="#1a6eff" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="18" y1="26" x2="18" y2="34" stroke="#1a6eff" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="2"  y1="18" x2="10" y2="18" stroke="#1a6eff" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="26" y1="18" x2="34" y2="18" stroke="#1a6eff" stroke-width="2.5" stroke-linecap="round"/>
  </svg>`,
  iconSize: [36, 36], iconAnchor: [18, 18], className: ''
});

let marker = null;
let trail = L.polyline([], {color:'#1a6eff', weight:2, opacity:.6}).addTo(map);
let trailPts = [];
let firstFix = false;

// ── SSE ────────────────────────────────────────────────────────────────────
const dot   = document.getElementById('conn-dot');
const badge = document.getElementById('armed-badge');
const es    = new EventSource('/events');

es.onopen = () => { dot.classList.add('ok'); };
es.onerror = () => { dot.classList.remove('ok'); };

es.onmessage = (e) => {
  const d = JSON.parse(e.data);

  // connection
  dot.classList.toggle('ok', d.connected);

  // armed
  badge.textContent = d.armed ? 'ARMED' : 'DISARMED';
  badge.className   = d.armed ? 'armed' : 'disarmed';

  // position
  document.getElementById('lat').textContent = d.lat.toFixed(6) + ' °';
  document.getElementById('lon').textContent = d.lon.toFixed(6) + ' °';
  document.getElementById('alt').textContent = d.alt.toFixed(1) + ' m';
  document.getElementById('hdg').textContent = d.heading.toFixed(1) + ' °';

  // battery
  const pct = Math.round(d.battery * 100);
  const batEl = document.getElementById('bat');
  batEl.textContent = pct + '%';
  batEl.className = 'value' + (pct < 15 ? ' crit' : pct < 20 ? ' warn' : '');
  const fill = document.getElementById('battery-fill');
  fill.style.width = pct + '%';
  fill.style.background = pct < 15 ? '#f85149' : pct < 20 ? '#d29922' : '#3fb950';

  // flight mode
  document.getElementById('mode-badge').textContent = d.flight_mode;

  // GPS
  const fixLabel = GPS_FIX[d.gps_fix] || 'Unknown';
  document.getElementById('gps-fix').textContent  = fixLabel;
  document.getElementById('gps-sats').textContent = d.gps_sats + ' sats';
  const gdot = document.getElementById('gps-dot');
  gdot.className = 'gps-dot' + (d.gps_fix >= 3 ? ' fix3' : d.gps_fix >= 2 ? ' fix2' : '');

  // velocity
  document.getElementById('vn').textContent = d.vn.toFixed(1);
  document.getElementById('ve').textContent = d.ve.toFixed(1);
  document.getElementById('vd').textContent = d.vd.toFixed(1);

  // timestamp
  document.getElementById('ts').textContent = new Date().toLocaleTimeString();

  // map
  if (d.lat !== 0 || d.lon !== 0) {
    const pos = [d.lat, d.lon];
    if (!marker) {
      marker = L.marker(pos, {icon: droneIcon}).addTo(map);
    } else {
      marker.setLatLng(pos);
    }
    // rotate the SVG arrow to match heading
    marker.getElement().style.transform += ` rotate(${d.heading}deg)`;

    trailPts.push(pos);
    if (trailPts.length > 500) trailPts.shift();
    trail.setLatLngs(trailPts);

    if (!firstFix) {
      map.setView(pos, 18);
      firstFix = true;
    }
  }
};
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# HTTP request handler
# ---------------------------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    """Minimal HTTP handler: serves HTML at / and SSE at /events."""

    def log_message(self, fmt: str, *args: object) -> None:  # silence access log
        pass

    def handle_error(self) -> None:  # silence connection-reset noise
        pass

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()  # type: ignore[misc]
        except (ConnectionResetError, BrokenPipeError, TimeoutError):
            pass

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            body = _HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            try:
                while True:
                    payload = json.dumps(_state.snapshot())
                    self.wfile.write(f"data: {payload}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.5)  # 2 Hz
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        elif self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        else:
            self.send_response(404)
            self.end_headers()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class DashboardServer:
    """
    Threaded HTTP + SSE server for the live telemetry dashboard.

    Parameters
    ----------
    host : str
        Bind address (default ``"0.0.0.0"`` — accessible from LAN).
    port : int
        Port to listen on (default ``8765``).
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 8765) -> None:
        self._host = host
        self._port = port
        self._server: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the dashboard HTTP server in a background daemon thread."""
        self._server = HTTPServer((self._host, self._port), _Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="dashboard-http",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Dashboard started — open http://localhost:%d in your browser",
            self._port,
        )

    def stop(self) -> None:
        """Gracefully shut down the HTTP server."""
        if self._server:
            self._server.shutdown()
            logger.info("Dashboard stopped.")

    # ------------------------------------------------------------------
    # Telemetry update (call from asyncio loop — thread-safe)
    # ------------------------------------------------------------------

    def update(self, snapshot: TelemetrySnapshot) -> None:
        """Push a new telemetry snapshot to all connected browsers."""
        _state.update(snapshot)
