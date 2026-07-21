import { useEffect, useRef, useState } from "react";
import { wsUrlForSession } from "../api";

const CAPTURE_INTERVAL_MS = 250;

export default function LiveView({ sessionId, onResult, onConnectionChange, onSocketReady, result }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const wsRef = useRef(null);
  const intervalRef = useRef(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);

  const captureAndSend = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ws = wsRef.current;
    if (!video || !canvas || !ws || ws.readyState !== WebSocket.OPEN) return;
    if (!video.videoWidth) return;
    const ctx = canvas.getContext("2d");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.6);
    ws.send(JSON.stringify({ frame: dataUrl }));
  };

  const stop = () => {
    clearInterval(intervalRef.current);
    intervalRef.current = null;
    wsRef.current?.close();
    wsRef.current = null;
    const stream = videoRef.current?.srcObject;
    stream?.getTracks().forEach((t) => t.stop());
    setRunning(false);
    onConnectionChange?.(false);
    onSocketReady?.(null);
  };

  const start = async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
        audio: false,
      });
      videoRef.current.srcObject = stream;
      await videoRef.current.play();

      const ws = new WebSocket(wsUrlForSession(sessionId));
      ws.onopen = () => {
        onConnectionChange?.(true);
        onSocketReady?.((obj) => ws.send(JSON.stringify(obj)));
      };
      ws.onclose = () => {
        onConnectionChange?.(false);
        onSocketReady?.(null);
      };
      ws.onerror = () => setError("WebSocket error — is the backend running on port 8000?");
      ws.onmessage = (event) => {
        try {
          onResult(JSON.parse(event.data));
        } catch {
          /* ignore malformed frame */
        }
      };
      wsRef.current = ws;
      intervalRef.current = setInterval(captureAndSend, CAPTURE_INTERVAL_MS);
      setRunning(true);
    } catch (err) {
      setError(err.message || String(err));
    }
  };

  useEffect(() => () => stop(), []);

  const story = result?.story;
  const caption = story?.subtitle || story?.guidance || null;
  const captionKind = story?.subtitle ? "subtitle" : story?.guidance ? "guidance" : null;

  return (
    <div className="live-view">
      <div className="video-frame">
        <video ref={videoRef} className="live-video" muted playsInline />
        {!running && <div className="video-placeholder">Camera is off</div>}
        {running && caption && (
          <div className={`caption-overlay caption-${captionKind}`}>{caption}</div>
        )}
      </div>
      <canvas ref={canvasRef} style={{ display: "none" }} />
      <div className="live-controls">
        {!running ? (
          <button className="btn btn-primary" onClick={start}>
            Start Camera
          </button>
        ) : (
          <button className="btn btn-stop" onClick={stop}>
            Stop Camera
          </button>
        )}
      </div>
      {error && <p className="error-text">{error}</p>}
    </div>
  );
}
