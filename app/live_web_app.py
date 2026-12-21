"""Hands-free Live Camera Web App for Chinese Chess (Xiangqi) Best-Move Assistance.

Point your laptop webcam / USB camera / phone camera (via browser or DroidCam/Iriun) at a live match:
  - Streams buttery-smooth 30 FPS live video in the browser
  - Automatically scans the board every ~1 second (no clicking required!)
  - Skips shaky/blurry frames automatically via Laplacian sharpness check (Chap 03)
  - Projects the detected board border + glowing green best-move arrow straight onto the live video via H_inv (Chap 04)
  - Also displays the top-down rectified board, Red/Black piece counts, FEN, and evaluation score

Run:
    python app/live_web_app.py --port 8000
Then open:
    http://localhost:8000
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.board_rectifier import BoardGeometry, auto_orient_warped_board, detect_board_corners_auto, warp_board
from src.config import LAP_BLUR_THRESHOLD, REAL_BOARD_CFG, REAL_CNN_ROT360_CKPT, REAL_REF_DIR
from src.move_advisor import suggest_best_move
from src.piece_detector import detect_pieces_lab_peaks
from src.piece_recognizers import BasePieceRecognizer, CNNPieceRecognizer, SIFTPieceRecognizer, load_piece_templates
from src.pipeline import visualize_predictions
from src.rule_postprocessor import decode_with_xiangqi_rules
from src.xiangqi_constants import (
    PIECE_NAMES_EN,
    board_to_fen,
    count_pieces,
)

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Chinese Chess Live Move Assistant (CV)</title>
  <style>
    :root {
      --bg: #0f1419; --card: #182028; --border: #2a3642;
      --text: #eef2f6; --muted: #8b9bb0; --green: #22c55e; --red: #ef4444; --blue: #38bdf8;
    }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); }
    header {
      padding: 12px 20px; border-bottom: 1px solid var(--border);
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
      background: #131a22;
    }
    header h1 { margin: 0; font-size: 1.15rem; display: flex; align-items: center; gap: 8px; }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    button, select, label.btn {
      background: #23303d; color: var(--text); border: 1px solid var(--border);
      padding: 7px 12px; border-radius: 8px; cursor: pointer; font-size: 0.88rem; font-weight: 600;
    }
    button:hover, label.btn:hover { background: #2c3c4c; }
    button.active-red { background: #991b1b; border-color: var(--red); }
    button.active-black { background: #1e3a5f; border-color: var(--blue); }
    button.active-green { background: #14532d; border-color: var(--green); }
    main {
      display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px;
      padding: 16px; max-width: 1440px; margin: 0 auto;
    }
    @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 14px; display: flex; flex-direction: column; gap: 12px;
    }
    .stage-wrap {
      position: relative; width: 100%; background: #000; border-radius: 10px; overflow: hidden;
      aspect-ratio: 4 / 3; display: flex; align-items: center; justify-content: center;
    }
    #camVideo, #uploadedImg { width: 100%; height: 100%; object-fit: contain; display: block; }
    #uploadedImg { display: none; }
    #arCanvas {
      position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none;
    }
    .move-banner {
      background: linear-gradient(135deg, #0d2b1c, #132533);
      border: 1px solid #1f6b43; border-radius: 10px; padding: 14px 16px;
    }
    .move-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--green); font-weight: 700; }
    .move-main { font-size: 1.35rem; font-weight: 800; margin-top: 4px; color: #fff; }
    .move-sub { font-size: 0.88rem; color: var(--muted); margin-top: 4px; }
    .status-row { display: flex; justify-content: space-between; font-size: 0.84rem; color: var(--muted); flex-wrap: wrap; gap: 8px; }
    .pill { padding: 3px 9px; border-radius: 999px; background: #23303d; color: var(--text); font-weight: 600; }
    .pill.ok { background: #14532d; color: #86efac; }
    .pill.warn { background: #451a03; color: #fcd34d; }
    #rectifiedImg { width: 100%; max-height: 520px; object-fit: contain; border-radius: 10px; background: #0b0f14; }
    .fen-box {
      font-family: ui-monospace, Consolas, monospace; font-size: 0.78rem;
      background: #0f1419; border: 1px solid var(--border); padding: 8px 10px;
      border-radius: 8px; word-break: break-all; color: #cbd5e1;
    }
    input[type="file"] { display: none; }
  </style>
</head>
<body>
  <header>
    <h1>♟️ Chinese Chess Live Camera Assistant</h1>
    <div class="controls">
      <select id="cameraSelect" title="Select Camera"></select>
      <button id="btnStartCam" class="active-green">Start Camera</button>
      <button id="btnAuto" class="active-green">Auto-Scan: ON</button>
      <button id="btnRed" class="active-red">Side: RED</button>
      <button id="btnBlack">Side: BLACK</button>
      <select id="recSelect" title="Recognizer">
        <option value="sift" selected>SIFT + Rules (99.1% matched)</option>
        <option value="cnn" id="cnnOpt">CNN + Rules (Fastest)</option>
      </select>
      <span id="cnnHint" style="display:none; font-size:0.78rem; color:#fcd34d;"></span>
      <select id="intervalSelect" title="Scan interval">
        <option value="700">Every 0.7s</option>
        <option value="1100" selected>Every 1.1s</option>
        <option value="1800">Every 1.8s</option>
      </select>
      <label class="btn" for="fileInput">Upload Photo</label>
      <input id="fileInput" type="file" accept="image/*" />
    </div>
  </header>

  <main>
    <section class="card">
      <div class="status-row">
        <span><strong>Live Camera + AR Best-Move Arrow</strong> (just point at the board!)</span>
        <span id="statusPill" class="pill">Ready</span>
      </div>
      <div class="stage-wrap" id="stageWrap">
        <video id="camVideo" autoplay playsinline muted></video>
        <img id="uploadedImg" alt="Uploaded board" />
        <canvas id="arCanvas"></canvas>
      </div>
      <div class="move-banner">
        <div class="move-label">Recommended Next Move</div>
        <div class="move-main" id="moveMain">Point camera at your Xiangqi board...</div>
        <div class="move-sub" id="moveSub">Hold steady near top-down (~70°–90°) with all 4 board corners visible.</div>
      </div>
    </section>

    <section class="card">
      <div class="status-row">
        <span><strong>Rectified Digital Board &amp; Piece Verification</strong></span>
        <span id="countPill" class="pill">Pieces: --</span>
      </div>
      <img id="rectifiedImg" alt="Rectified board overlay will appear here" />
      <div class="fen-box" id="fenBox">FEN: waiting for board...</div>
      <div class="status-row">
        <span id="latencyInfo">Latency: -- ms</span>
        <span id="engineInfo">Engine: --</span>
      </div>
    </section>
  </main>

  <canvas id="captureCanvas" style="display:none;"></canvas>

  <script>
    const video = document.getElementById('camVideo');
    const uploadedImg = document.getElementById('uploadedImg');
    const arCanvas = document.getElementById('arCanvas');
    const arCtx = arCanvas.getContext('2d');
    const captureCanvas = document.getElementById('captureCanvas');
    const capCtx = captureCanvas.getContext('2d');

    const cameraSelect = document.getElementById('cameraSelect');
    const btnStartCam = document.getElementById('btnStartCam');
    const btnAuto = document.getElementById('btnAuto');
    const btnRed = document.getElementById('btnRed');
    const btnBlack = document.getElementById('btnBlack');
    const recSelect = document.getElementById('recSelect');
    const cnnOpt = document.getElementById('cnnOpt');
    const cnnHint = document.getElementById('cnnHint');
    const intervalSelect = document.getElementById('intervalSelect');
    const fileInput = document.getElementById('fileInput');

    const statusPill = document.getElementById('statusPill');
    const countPill = document.getElementById('countPill');
    const moveMain = document.getElementById('moveMain');
    const moveSub = document.getElementById('moveSub');
    const rectifiedImg = document.getElementById('rectifiedImg');
    const fenBox = document.getElementById('fenBox');
    const latencyInfo = document.getElementById('latencyInfo');
    const engineInfo = document.getElementById('engineInfo');

    let stream = null;
    let autoScan = true;
    let side = 'red';
    let busy = false;
    let timer = null;
    let mode = 'camera'; // 'camera' or 'upload'
    let lastAR = null;

    function setStatus(text, cls = '') {
      statusPill.textContent = text;
      statusPill.className = 'pill ' + cls;
    }

    async function listCameras() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
      const devices = await navigator.mediaDevices.enumerateDevices();
      const vids = devices.filter(d => d.kind === 'videoinput');
      cameraSelect.innerHTML = '';
      vids.forEach((d, idx) => {
        const opt = document.createElement('option');
        opt.value = d.deviceId;
        opt.textContent = d.label || `Camera ${idx + 1}`;
        cameraSelect.appendChild(opt);
      });
    }

    async function startCamera(deviceId = null) {
      mode = 'camera';
      uploadedImg.style.display = 'none';
      video.style.display = 'block';
      if (stream) {
        stream.getTracks().forEach(t => t.stop());
      }
      const constraints = {
        video: deviceId
          ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 960 } }
          : { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      };
      try {
        stream = await navigator.mediaDevices.getUserMedia(constraints);
        video.srcObject = stream;
        await listCameras();
        if (deviceId) cameraSelect.value = deviceId;
        setStatus('Camera live — auto-scanning', 'ok');
        scheduleNext();
      } catch (err) {
        setStatus('Camera blocked — use Upload Photo', 'warn');
        moveMain.textContent = 'Could not open webcam: ' + err.message;
      }
    }

    function drawAR(arData, srcW, srcH) {
      const rect = arCanvas.getBoundingClientRect();
      arCanvas.width = rect.width;
      arCanvas.height = rect.height;
      arCtx.clearRect(0, 0, arCanvas.width, arCanvas.height);
      if (!arData || !srcW || !srcH) return;

      // Map image pixel coordinates into object-fit: contain display box
      const scale = Math.min(arCanvas.width / srcW, arCanvas.height / srcH);
      const offX = (arCanvas.width - srcW * scale) / 2;
      const offY = (arCanvas.height - srcH * scale) / 2;
      const mapPt = ([x, y]) => [offX + x * scale, offY + y * scale];

      // Draw detected board boundary quad
      if (arData.quad && arData.quad.length === 4) {
        arCtx.beginPath();
        arData.quad.forEach((p, i) => {
          const [mx, my] = mapPt(p);
          if (i === 0) arCtx.moveTo(mx, my); else arCtx.lineTo(mx, my);
        });
        arCtx.closePath();
        arCtx.strokeStyle = 'rgba(34, 197, 94, 0.85)';
        arCtx.lineWidth = 3;
        arCtx.stroke();
      }

      // Draw glowing AR best-move arrow right over the live match!
      if (arData.arrow && arData.arrow.length === 2) {
        const [x0, y0] = mapPt(arData.arrow[0]);
        const [x1, y1] = mapPt(arData.arrow[1]);
        const angle = Math.atan2(y1 - y0, x1 - x0);
        const headLen = 22;

        // Outer black outline for readability on any wood/piece color
        arCtx.lineCap = 'round';
        arCtx.strokeStyle = 'rgba(0, 0, 0, 0.85)';
        arCtx.lineWidth = 11;
        arCtx.beginPath(); arCtx.moveTo(x0, y0); arCtx.lineTo(x1, y1); arCtx.stroke();

        // Inner bright neon green arrow
        arCtx.strokeStyle = '#22ff66';
        arCtx.lineWidth = 6;
        arCtx.beginPath(); arCtx.moveTo(x0, y0); arCtx.lineTo(x1, y1); arCtx.stroke();

        // Source highlight ring
        arCtx.beginPath(); arCtx.arc(x0, y0, 14, 0, Math.PI * 2);
        arCtx.strokeStyle = '#22ff66'; arCtx.lineWidth = 3; arCtx.stroke();

        // Arrowhead
        arCtx.fillStyle = '#22ff66';
        arCtx.beginPath();
        arCtx.moveTo(x1, y1);
        arCtx.lineTo(x1 - headLen * Math.cos(angle - Math.PI / 6), y1 - headLen * Math.sin(angle - Math.PI / 6));
        arCtx.lineTo(x1 - headLen * Math.cos(angle + Math.PI / 6), y1 - headLen * Math.sin(angle + Math.PI / 6));
        arCtx.closePath();
        arCtx.fill();
      }
    }

    async function sendFrame(dataUrl, srcW, srcH) {
      if (busy) return;
      busy = true;
      try {
        const resp = await fetch('/api/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            image: dataUrl,
            side: side,
            recognizer: recSelect.value,
          }),
        });
        const data = await resp.json();
        if (!data.ok) {
          setStatus(data.message || 'Searching for board...', 'warn');
          if (data.skipped_blur) {
            // Keep last stable AR arrow during hand movement
          } else {
            drawAR(null, srcW, srcH);
          }
          return;
        }
        setStatus(`Locked (${data.num_pieces} pieces)`, 'ok');
        countPill.textContent = `Pieces: ${data.num_pieces} (Red ${data.red_count} / Black ${data.black_count})`;
        fenBox.textContent = 'FEN: ' + data.fen;
        latencyInfo.textContent = `Latency: ${data.latency_ms.toFixed(0)} ms (${data.recognizer})`;
        engineInfo.textContent = `Engine: ${data.engine || 'N/A'}`;
        rectifiedImg.src = 'data:image/jpeg;base64,' + data.rectified_b64;

        if (data.move_text) {
          moveMain.textContent = data.move_text;
          moveSub.textContent = `UCI: ${data.move_uci} | Score: ${data.score_cp >= 0 ? '+' : ''}${data.score_cp} cp for ${side.toUpperCase()}`;
        } else {
          moveMain.textContent = 'No legal move found (check piece badges on right)';
          moveSub.textContent = 'Ensure both Generals are visible and lighting is clear.';
        }
        lastAR = { ar: data.ar, w: srcW, h: srcH };
        drawAR(data.ar, srcW, srcH);
      } catch (e) {
        setStatus('Server error: ' + e.message, 'warn');
      } finally {
        busy = false;
      }
    }

    function captureAndAnalyze() {
      if (mode !== 'camera' || !autoScan || busy || !video.videoWidth) return;
      // Scale frame to max 960px wide for snappy real-time transfer
      const maxW = 960;
      const scale = Math.min(1.0, maxW / video.videoWidth);
      const cw = Math.round(video.videoWidth * scale);
      const ch = Math.round(video.videoHeight * scale);
      captureCanvas.width = cw;
      captureCanvas.height = ch;
      capCtx.drawImage(video, 0, 0, cw, ch);
      const dataUrl = captureCanvas.toDataURL('image/jpeg', 0.85);
      sendFrame(dataUrl, cw, ch);
    }

    function scheduleNext() {
      if (timer) clearInterval(timer);
      timer = setInterval(captureAndAnalyze, parseInt(intervalSelect.value, 10));
    }

    btnStartCam.onclick = () => startCamera(cameraSelect.value || null);
    cameraSelect.onchange = () => startCamera(cameraSelect.value);
    intervalSelect.onchange = () => scheduleNext();
    btnAuto.onclick = () => {
      autoScan = !autoScan;
      btnAuto.textContent = autoScan ? 'Auto-Scan: ON' : 'Auto-Scan: PAUSED';
      btnAuto.className = autoScan ? 'active-green' : '';
    };
    btnRed.onclick = () => {
      side = 'red';
      btnRed.className = 'active-red';
      btnBlack.className = '';
      if (mode === 'upload' && uploadedImg.src) analyzeUploadedImg();
    };
    btnBlack.onclick = () => {
      side = 'black';
      btnBlack.className = 'active-black';
      btnRed.className = '';
      if (mode === 'upload' && uploadedImg.src) analyzeUploadedImg();
    };
    recSelect.onchange = () => {
      if (mode === 'upload' && uploadedImg.src) analyzeUploadedImg();
    };

    function analyzeUploadedImg() {
      const maxW = 1080;
      const scale = Math.min(1.0, maxW / uploadedImg.naturalWidth);
      const cw = Math.round(uploadedImg.naturalWidth * scale);
      const ch = Math.round(uploadedImg.naturalHeight * scale);
      captureCanvas.width = cw; captureCanvas.height = ch;
      capCtx.drawImage(uploadedImg, 0, 0, cw, ch);
      sendFrame(captureCanvas.toDataURL('image/jpeg', 0.9), cw, ch);
    }

    fileInput.onchange = (e) => {
      const f = e.target.files[0];
      if (!f) return;
      mode = 'upload';
      if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
      video.style.display = 'none';
      uploadedImg.style.display = 'block';
      const reader = new FileReader();
      reader.onload = () => {
        uploadedImg.onload = () => analyzeUploadedImg();
        uploadedImg.src = reader.result;
      };
      reader.readAsDataURL(f);
    };

    window.addEventListener('resize', () => {
      if (lastAR) drawAR(lastAR.ar, lastAR.w, lastAR.h);
    });

    async function syncBackendCapabilities() {
      try {
        const resp = await fetch('/health');
        const info = await resp.json();
        if (!info.cnn_available) {
          cnnOpt.disabled = true;
          cnnOpt.textContent = 'CNN (Checkpoint missing)';
          if (recSelect.value === 'cnn') recSelect.value = 'sift';
          cnnHint.style.display = 'inline';
          cnnHint.textContent = info.cnn_help || 'CNN disabled: run python scripts/train_real_model.py';
        }
      } catch (_) {}
    }

    // Check available models, then auto-start camera on page load
    syncBackendCapabilities();
    startCamera();
  </script>
</body>
</html>
"""


class LiveAssistantState:
    """Thread-safe holder for loaded SIFT & optional CNN recognizers."""

    def __init__(self, ref_dir: Path, cnn_weights: Path, engine_path: Optional[Path] = None):
        self.geom = BoardGeometry(cell_size=REAL_BOARD_CFG.cell_size, margin=REAL_BOARD_CFG.margin)
        self.engine_path = engine_path
        self.cnn_weights = Path(cnn_weights)
        self.lock = threading.Lock()

        templates = load_piece_templates(ref_dir)
        self.recognizers: Dict[str, BasePieceRecognizer] = {
            "sift": SIFTPieceRecognizer(templates),
        }
        if self.cnn_weights.is_file():
            self.recognizers["cnn"] = CNNPieceRecognizer.load(self.cnn_weights)

    @property
    def cnn_available(self) -> bool:
        return "cnn" in self.recognizers

    def analyze_frame(
        self,
        image_bgr: np.ndarray,
        side: str = "red",
        recognizer_key: str = "sift",
        blur_threshold: float = LAP_BLUR_THRESHOLD,
    ) -> Dict[str, Any]:
        import time

        t0 = time.perf_counter()

        if recognizer_key not in self.recognizers:
            if recognizer_key == "cnn":
                return {
                    "ok": False,
                    "skipped_blur": False,
                    "error_code": "cnn_unavailable",
                    "recognizer_key": None,
                    "recognizer": None,
                    "message": (
                        f"CNN checkpoint not found at {self.cnn_weights}. "
                        "Download or run `python scripts/train_real_model.py`, or switch to SIFT."
                    ),
                }
            return {
                "ok": False,
                "skipped_blur": False,
                "error_code": "unknown_recognizer",
                "recognizer_key": None,
                "recognizer": None,
                "message": f"Unknown recognizer '{recognizer_key}'. Available: {list(self.recognizers.keys())}",
            }

        # Chap 03 Laplacian sharpness guard: skip blurry frames during hand movement
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if sharpness < blur_threshold:
            return {"ok": False, "skipped_blur": True, "message": f"Blurry / moving (sharpness={sharpness:.0f})"}

        quad, corner_method = detect_board_corners_auto(image_bgr)
        if quad is None:
            return {"ok": False, "skipped_blur": False, "message": "Board not found — show all 4 corners"}

        warped, H, H_inv = warp_board(
            image_bgr,
            quad,
            geom=self.geom,
            board_padding_ratio=REAL_BOARD_CFG.padding_x,
            board_padding_y=REAL_BOARD_CFG.padding_y,
            auto_portrait=REAL_BOARD_CFG.auto_portrait,
        )
        warped, H, H_inv, dets, _ = auto_orient_warped_board(
            warped, H, H_inv, self.geom, lambda img: detect_pieces_lab_peaks(img, geom=self.geom)
        )
        if len(dets) < 2:
            return {"ok": False, "skipped_blur": False, "message": "Too few pieces detected"}

        rec = self.recognizers[recognizer_key]
        with self.lock:
            probs = np.vstack([rec.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in dets])

        board, _ = decode_with_xiangqi_rules(dets, probs)
        side_char = "b" if side.lower() == "black" else "w"
        fen = board_to_fen(board, side_to_move=side_char)
        counts = count_pieces(board)
        advice = suggest_best_move(board, side=side, depth=3, engine_path=self.engine_path)

        annotated = visualize_predictions(warped, dets, board, geom=self.geom, move_advice=advice)
        ok_enc, jpg_buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        rect_b64 = base64.b64encode(jpg_buf.tobytes()).decode("ascii") if ok_enc else ""

        # Project grid outline + best-move arrow back to camera frame coordinates via H_inv!
        grid_quad = self.geom.outer_grid_corners().reshape(-1, 1, 2).astype(np.float32)
        cam_quad = cv2.perspectiveTransform(grid_quad, H_inv).reshape(4, 2).tolist()
        cam_arrow = None
        if advice is not None:
            w_pts = np.array(
                [self.geom.intersection_xy(*advice.from_rc), self.geom.intersection_xy(*advice.to_rc)],
                dtype=np.float32,
            ).reshape(-1, 1, 2)
            cam_arrow = cv2.perspectiveTransform(w_pts, H_inv).reshape(2, 2).tolist()

        move_text = None
        if advice is not None:
            pname = PIECE_NAMES_EN.get(advice.piece_code, advice.piece_code)
            cap = f" × {PIECE_NAMES_EN[advice.captured_code]}" if advice.captured_code else ""
            move_text = f"{pname}: {advice.from_rc} → {advice.to_rc}{cap}"

        return {
            "ok": True,
            "corner_method": corner_method,
            "recognizer_key": recognizer_key,
            "recognizer": f"{rec.name} + Rules",
            "num_pieces": len(dets),
            "red_count": sum(v for k, v in counts.items() if k.isupper()),
            "black_count": sum(v for k, v in counts.items() if k.islower()),
            "fen": fen,
            "move_text": move_text,
            "move_uci": advice.uci if advice else None,
            "score_cp": advice.score_cp if advice else 0,
            "engine": advice.engine_name if advice else None,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "rectified_b64": rect_b64,
            "ar": {"quad": cam_quad, "arrow": cam_arrow},
        }


def make_handler(state: LiveAssistantState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass  # Keep console clean during live auto-scanning

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/health":
                self._send_json(
                    {
                        "status": "ok",
                        "recognizers": list(state.recognizers.keys()),
                        "cnn_available": state.cnn_available,
                        "cnn_weights": str(state.cnn_weights),
                        "cnn_help": (
                            None
                            if state.cnn_available
                            else "CNN disabled (missing checkpoint): download official weights or run `python scripts/train_real_model.py`."
                        ),
                    }
                )
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/analyze":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                img_str: str = req["image"]
                if "," in img_str:
                    img_str = img_str.split(",", 1)[1]
                img_bytes = base64.b64decode(img_str)
                arr = np.frombuffer(img_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    self._send_json({"ok": False, "message": "Invalid image data"}, status=400)
                    return

                res = state.analyze_frame(
                    bgr,
                    side=req.get("side", "red"),
                    recognizer_key=req.get("recognizer", "sift"),
                )
                self._send_json(res)
            except Exception as exc:
                self._send_json({"ok": False, "message": str(exc)}, status=500)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the hands-free Xiangqi Live Camera Web App.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ref-dir", type=Path, default=REAL_REF_DIR)
    parser.add_argument("--weights", type=Path, default=REAL_CNN_ROT360_CKPT)
    parser.add_argument("--engine", type=Path, default=None, help="Optional Pikafish UCI executable path.")
    args = parser.parse_args()

    print("[INFO] Loading Xiangqi recognizers (SIFT + CNN)...")
    state = LiveAssistantState(args.ref_dir, args.weights, engine_path=args.engine)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[READY] Chinese Chess Live Camera Assistant running at: http://{args.host}:{args.port}")
    print("        Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
