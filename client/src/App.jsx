import { useEffect, useMemo, useRef, useState } from "react";

const API_DEFAULT = "http://127.0.0.1:8000";

const severityRank = {
  high: 3,
  medium: 2,
  low: 1,
};

function toWsUrl(apiBase) {
  const trimmed = (apiBase || "").trim();
  if (!trimmed) {
    return "";
  }
  if (trimmed.startsWith("ws://") || trimmed.startsWith("wss://")) {
    return `${trimmed.replace(/\/$/, "")}/ws/infer`;
  }
  if (trimmed.startsWith("https://")) {
    return `${trimmed.replace("https://", "wss://").replace(/\/$/, "")}/ws/infer`;
  }
  return `${trimmed.replace("http://", "ws://").replace(/\/$/, "")}/ws/infer`;
}

async function getCameraPermissionState() {
  if (!navigator.permissions?.query) {
    return "unknown";
  }

  try {
    const status = await navigator.permissions.query({ name: "camera" });
    return status.state || "unknown";
  } catch {
    return "unknown";
  }
}

function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const wsRef = useRef(null);
  const liveTimerRef = useRef(null);
  const inFlightRef = useRef(false);
  const speechQueueRef = useRef([]);
  const speakingRef = useRef(false);
  const speechCooldownRef = useRef({});
  const lastGoodResultRef = useRef(null);
  const lastGoodResultAtRef = useRef(0);
  const overlayHoldMs = 1200;

  const [apiBase, setApiBase] = useState(API_DEFAULT);
  const [streaming, setStreaming] = useState(false);
  const [sensitivity, setSensitivity] = useState(1.0);
  const [dangerOnly, setDangerOnly] = useState(false);
  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [targetFps, setTargetFps] = useState(3);
  const [wsConnected, setWsConnected] = useState(false);
  const [liveRunning, setLiveRunning] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [processingMs, setProcessingMs] = useState(0);
  const [error, setError] = useState("");

  const sortedDetections = useMemo(() => {
    if (!result?.detections) {
      return [];
    }
    return [...result.detections].sort((a, b) => b.threat_score - a.threat_score);
  }, [result]);

  const freeSpaceLabel = useMemo(() => {
    if (!result?.free_space) {
      return "No path data yet";
    }
    const left = result.free_space.left ? "L:Free" : "L:Block";
    const center = result.free_space.center ? "C:Free" : "C:Block";
    const right = result.free_space.right ? "R:Free" : "R:Block";
    return `${left} | ${center} | ${right}`;
  }, [result]);

  const freeSpaceState = useMemo(() => {
    return {
      left: Boolean(result?.free_space?.left ?? true),
      center: Boolean(result?.free_space?.center ?? true),
      right: Boolean(result?.free_space?.right ?? true),
    };
  }, [result]);

  const renderOverlay = () => {
    const video = videoRef.current;
    const overlay = overlayCanvasRef.current;
    if (!video || !overlay) {
      return;
    }

    const width = video.clientWidth;
    const height = video.clientHeight;
    if (!width || !height) {
      return;
    }

    const now = Date.now();
    const currentDetections = result?.detections || [];
    if (currentDetections.length > 0) {
      lastGoodResultRef.current = result;
      lastGoodResultAtRef.current = now;
    }

    const displayResult = currentDetections.length > 0
      ? result
      : (lastGoodResultRef.current && (now - lastGoodResultAtRef.current) <= overlayHoldMs
        ? lastGoodResultRef.current
        : null);

    const detections = displayResult?.detections || [];
    overlay.width = width;
    overlay.height = height;
    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, width, height);

    if (!detections.length || !displayResult?.frame_width || !displayResult?.frame_height) {
      return;
    }

    const scaleX = width / displayResult.frame_width;
    const scaleY = height / displayResult.frame_height;

    ctx.lineWidth = 3;
    ctx.font = "600 14px Segoe UI, sans-serif";
    ctx.textBaseline = "top";

    detections.forEach((det) => {
      const { bbox } = det;
      if (!bbox) {
        return;
      }

      const x = bbox.x1 * scaleX;
      const y = bbox.y1 * scaleY;
      const boxW = (bbox.x2 - bbox.x1) * scaleX;
      const boxH = (bbox.y2 - bbox.y1) * scaleY;
      const danger = Boolean(det.is_danger);
      const color = danger ? "#ff4d4f" : det.confidence_tier === "medium" ? "#ffb020" : "#00c2ff";
      const label = `${det.label} • ${det.distance_ft.toFixed(1)} ft • TS ${det.threat_score.toFixed(1)}`;

      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.strokeRect(x, y, boxW, boxH);

      const textWidth = ctx.measureText(label).width;
      const textHeight = 18;
      const tagX = Math.max(4, x);
      const tagY = Math.max(4, y - textHeight - 6);
      ctx.fillStyle = color;
      ctx.fillRect(tagX, tagY, textWidth + 14, textHeight + 8);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, tagX + 7, tagY + 4);
    });
  };

  const renderPathBar = () => {
    const leftClass = freeSpaceState.left ? "nav-ok" : "nav-blocked";
    const centerClass = freeSpaceState.center ? "nav-ok" : "nav-blocked";
    const rightClass = freeSpaceState.right ? "nav-ok" : "nav-blocked";

    const leftLabel = freeSpaceState.left ? "◀ Left ✓" : "◀ Left ✗";
    const centerLabel = freeSpaceState.center ? "● Ahead ✓" : "● Ahead ✗";
    const rightLabel = freeSpaceState.right ? "Right ▶ ✓" : "Right ▶ ✗";

    return (
      <div className="nav-bar" aria-label="Free path status">
        <span className={leftClass}>{leftLabel}</span>
        <span className={centerClass}>{centerLabel}</span>
        <span className={rightClass}>{rightLabel}</span>
      </div>
    );
  };

  const stopSpeech = () => {
    if (!window.speechSynthesis) {
      return;
    }
    window.speechSynthesis.cancel();
    speechQueueRef.current = [];
    speakingRef.current = false;
  };

  const speakNext = () => {
    if (!voiceEnabled || speakingRef.current || speechQueueRef.current.length === 0) {
      return;
    }

    const item = speechQueueRef.current.shift();
    if (!item || !window.speechSynthesis) {
      return;
    }

    speakingRef.current = true;
    const utterance = new SpeechSynthesisUtterance(item.text);
    utterance.rate = item.severity === "high" ? 1.02 : 0.95;
    utterance.pitch = item.severity === "high" ? 1.05 : 1.0;
    utterance.onend = () => {
      speakingRef.current = false;
      speakNext();
    };
    utterance.onerror = () => {
      speakingRef.current = false;
      speakNext();
    };
    window.speechSynthesis.speak(utterance);
  };

  const queueAlertsForSpeech = (alerts) => {
    if (!voiceEnabled || !Array.isArray(alerts) || alerts.length === 0) {
      return;
    }

    const now = Date.now();
    const sorted = [...alerts].sort((a, b) => (severityRank[b.severity] || 0) - (severityRank[a.severity] || 0));

    for (const alert of sorted) {
      if (!alert?.text || !alert?.key) {
        continue;
      }

      const cooldownMs = alert.severity === "high" ? 1400 : alert.severity === "medium" ? 2200 : 3000;
      const last = speechCooldownRef.current[alert.key] || 0;
      if ((now - last) < cooldownMs) {
        continue;
      }
      speechCooldownRef.current[alert.key] = now;

      if (alert.severity === "high") {
        // High-priority danger alerts interrupt lower-priority speech.
        if (window.speechSynthesis) {
          window.speechSynthesis.cancel();
        }
        speechQueueRef.current = [{ text: alert.text, severity: alert.severity }];
        speakingRef.current = false;
        speakNext();
        return;
      }

      if (speechQueueRef.current.length < 3) {
        speechQueueRef.current.push({ text: alert.text, severity: alert.severity });
      }
    }

    speakNext();
  };

  const connectWs = () => {
    const wsUrl = toWsUrl(apiBase);
    if (!wsUrl) {
      setError("Enter a valid API base URL first.");
      return false;
    }

    try {
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        setWsConnected(true);
        setError("");
      };

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          if (msg.type === "inference_result" && msg.ok) {
            setResult(msg);
            setProcessingMs(msg.processing_ms || 0);
            queueAlertsForSpeech(msg.alerts || []);
            window.requestAnimationFrame(renderOverlay);
          } else if (msg.type === "error") {
            setError(msg.error || "WebSocket server error");
          }
        } catch {
          setError("Failed to parse server response.");
        } finally {
          inFlightRef.current = false;
        }
      };

      ws.onerror = () => {
        setError("WebSocket connection failed.");
      };

      ws.onclose = () => {
        setWsConnected(false);
        inFlightRef.current = false;
      };
      return true;
    } catch {
      setError("Could not initialize WebSocket connection.");
      return false;
    }
  };

  const disconnectWs = () => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setWsConnected(false);
  };

  const captureFrameAsDataUrl = async () => {
    if (!videoRef.current || !canvasRef.current) {
      return null;
    }
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video.videoWidth || !video.videoHeight) {
      return null;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.75);
  };

  const sendFrameWs = async () => {
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN || inFlightRef.current) {
      return;
    }
    const image = await captureFrameAsDataUrl();
    if (!image) {
      return;
    }

    inFlightRef.current = true;
    wsRef.current.send(
      JSON.stringify({
        type: "frame",
        image,
        sensitivity,
        danger_only: dangerOnly,
        voice_enabled: voiceEnabled,
      })
    );
  };

  const startLiveLoop = () => {
    setError("");
    if (!streaming) {
      setError("Start the camera first.");
      return;
    }

    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      const started = connectWs();
      if (!started) {
        return;
      }
    }

    if (liveTimerRef.current) {
      window.clearInterval(liveTimerRef.current);
    }

    const intervalMs = Math.max(120, Math.floor(1000 / Math.max(1, targetFps)));
    liveTimerRef.current = window.setInterval(() => {
      sendFrameWs();
    }, intervalMs);
    setLiveRunning(true);
  };

  const stopLiveLoop = () => {
    if (liveTimerRef.current) {
      window.clearInterval(liveTimerRef.current);
      liveTimerRef.current = null;
    }
    inFlightRef.current = false;
    setLiveRunning(false);
  };

  const startCamera = async () => {
    setError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("This browser does not support camera capture.");
      return;
    }

    if (!window.isSecureContext) {
      setError("Camera access on phone requires HTTPS. Open the client over HTTPS (or localhost for local testing).");
      return;
    }

    try {
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: "environment" } },
          audio: false,
        });
      } catch {
        // Fallback for devices/browsers that reject facingMode constraints.
        stream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: false,
        });
      }

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setStreaming(true);
    } catch (err) {
      const permissionState = await getCameraPermissionState();
      const errorName = err?.name || "UnknownError";

      if (errorName === "NotAllowedError" || errorName === "SecurityError") {
        if (!window.isSecureContext) {
          setError("Camera blocked because the page is not secure. Use HTTPS on phone, then retry.");
        } else if (permissionState === "denied") {
          setError("Camera permission is denied for this site. Enable camera in browser site settings and reload.");
        } else {
          setError("Camera access was blocked. Check browser permission prompt and site camera settings.");
        }
        return;
      }

      if (errorName === "NotFoundError" || errorName === "OverconstrainedError") {
        setError("No usable camera was found with current constraints. Try another browser or disable rear-camera preference.");
        return;
      }

      setError(`Camera access failed (${errorName}). Check permissions and retry.`);
    }
  };

  const stopCamera = () => {
    stopLiveLoop();
    disconnectWs();
    stopSpeech();
    if (!videoRef.current?.srcObject) {
      return;
    }
    const tracks = videoRef.current.srcObject.getTracks();
    tracks.forEach((track) => track.stop());
    videoRef.current.srcObject = null;
    setStreaming(false);
  };

  const captureAndInfer = async () => {
    if (!videoRef.current || !canvasRef.current) {
      return;
    }
    setBusy(true);
    setError("");
    try {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const blob = await new Promise((resolve) => {
        canvas.toBlob(resolve, "image/jpeg", 0.85);
      });

      if (!blob) {
        throw new Error("Could not capture frame");
      }

      const formData = new FormData();
      formData.append("file", blob, "frame.jpg");
      formData.append("sensitivity", String(sensitivity));
      formData.append("danger_only", String(dangerOnly));

      const response = await fetch(`${apiBase}/infer`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`Server error: ${response.status}`);
      }

      const json = await response.json();
      if (!json.ok) {
        throw new Error(json.error || "Inference failed");
      }
      setResult(json);
    } catch (err) {
      setError(err.message || "Inference failed");
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    return () => {
      stopLiveLoop();
      disconnectWs();
      stopSpeech();
      if (videoRef.current?.srcObject) {
        const tracks = videoRef.current.srcObject.getTracks();
        tracks.forEach((track) => track.stop());
      }
    };
  }, []);

  useEffect(() => {
    if (!voiceEnabled) {
      stopSpeech();
    }
  }, [voiceEnabled]);

  useEffect(() => {
    renderOverlay();
  }, [result]);

  return (
    <div className="page">
      <header className="hero">
        <h1>Vision Assistant</h1>
        <p>Capture live frames and detect immediate path hazards from your phone.</p>
      </header>

      <section className="panel controls">
        <label>
          API Base URL
          <input
            value={apiBase}
            onChange={(e) => setApiBase(e.target.value)}
            placeholder="http://127.0.0.1:8000"
          />
        </label>

        <label>
          Sensitivity: {sensitivity.toFixed(2)}
          <input
            type="range"
            min="0.5"
            max="2"
            step="0.05"
            value={sensitivity}
            onChange={(e) => setSensitivity(Number(e.target.value))}
          />
        </label>

        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={dangerOnly}
            onChange={(e) => setDangerOnly(e.target.checked)}
          />
          Danger alerts only
        </label>

        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={voiceEnabled}
            onChange={(e) => setVoiceEnabled(e.target.checked)}
          />
          Voice alerts enabled
        </label>

        <label>
          Live FPS: {targetFps}
          <input
            type="range"
            min="1"
            max="10"
            step="1"
            value={targetFps}
            onChange={(e) => setTargetFps(Number(e.target.value))}
          />
        </label>

        <div className="button-row">
          <button onClick={startCamera} disabled={streaming}>Start Camera</button>
          <button onClick={stopCamera} disabled={!streaming}>Stop Camera</button>
          <button onClick={captureAndInfer} disabled={!streaming || busy}>
            {busy ? "Analyzing..." : "Analyze Frame"}
          </button>
        </div>

        <div className="button-row two-col">
          <button onClick={startLiveLoop} disabled={!streaming || liveRunning}>
            Start Live WS
          </button>
          <button onClick={stopLiveLoop} disabled={!liveRunning}>
            Stop Live WS
          </button>
        </div>

        <p className="status-line">
          WS: <strong>{wsConnected ? "Connected" : "Disconnected"}</strong> | Live: <strong>{liveRunning ? "Running" : "Stopped"}</strong> | Proc: <strong>{processingMs ? `${processingMs.toFixed(1)} ms` : "N/A"}</strong>
        </p>
        <p className="status-line">
          Frame cadence: <strong>{liveRunning ? `${targetFps} FPS target` : "manual / stopped"}</strong> | Box hold: <strong>{overlayHoldMs} ms</strong>
        </p>
        <div>
          <div className="section-label">Path Status</div>
          {renderPathBar()}
        </div>
        <p className="status-line">Path: <strong>{freeSpaceLabel}</strong></p>

        {error && <p className="error">{error}</p>}
      </section>

      <section className="panel feed">
        <div className="video-shell">
          <video ref={videoRef} autoPlay playsInline muted />
          <canvas ref={overlayCanvasRef} className="overlay-canvas" />
        </div>
        <canvas ref={canvasRef} style={{ display: "none" }} />
      </section>

      <section className="panel results">
        <h2>Detections</h2>
        {!result && <p>No analysis yet.</p>}
        {result && sortedDetections.length === 0 && <p>No detections found.</p>}
        {sortedDetections.length > 0 && (
          <div className="detection-grid">
            {sortedDetections.map((det, idx) => (
              <article className={`detection-card ${det.is_danger ? "danger" : det.confidence_tier}`} key={`${det.label}-${idx}`}>
                <div className="detection-topline">
                  <strong>{det.label}</strong>
                  <span className={`pill ${det.is_danger ? "danger" : det.confidence_tier}`}>{det.is_danger ? "Danger" : det.confidence_tier}</span>
                </div>
                <div className="detection-meta">{det.direction} | {det.distance_ft.toFixed(2)} ft | TS {det.threat_score.toFixed(1)}</div>
                <div className="detection-meta">Confidence: {det.confidence.toFixed(2)} | Motion: {det.motion_scenario || "unknown"}</div>
                <div className="detection-meta">Velocity: {det.rel_velocity_fps.toFixed(2)} ft/s | In path: {det.is_in_path ? "yes" : "no"}</div>
                <div className="detection-meta">BBox: {det.bbox.x1}, {det.bbox.y1}, {det.bbox.x2}, {det.bbox.y2}</div>
              </article>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}

export default App;
