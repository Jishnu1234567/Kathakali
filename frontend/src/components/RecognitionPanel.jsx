export default function RecognitionPanel({ result }) {
  if (!result) {
    return (
      <div className="panel recognition-panel">
        <h2>Recognition</h2>
        <p className="muted">Start the camera and perform a mudra to see results here.</p>
      </div>
    );
  }

  const confPct = Math.round((result.confidence || 0) * 100);
  const recognized = Boolean(result.mudra_name);
  const rasaPct = Math.round((result.rasa_confidence || 0) * 100);

  return (
    <div className="panel recognition-panel">
      <h2>Recognition</h2>
      {!result.hand_detected && <p className="muted">No hand detected in frame.</p>}
      {result.hand_detected && !recognized && (
        <p className="muted">Hand detected — gesture not confidently recognized.</p>
      )}
      {recognized && (
        <>
          <div className="mudra-name-row">
            <span className="mudra-name">{result.mudra_name}</span>
            <span className={`method-badge method-${result.method}`}>
              {result.method.replace("_", " ")}
            </span>
          </div>
          <div className="confidence-bar-track">
            <div className="confidence-bar-fill" style={{ width: `${confPct}%` }} />
          </div>
          <p className="confidence-label">
            {confPct}% confidence · {result.hand} hand
          </p>
          <p className="interpretation">{result.interpretation}</p>
        </>
      )}

      <div className="rasa-row">
        {result.face_detected && result.rasa_name ? (
          <>
            <span className="rasa-label">Expression:</span>
            <span className="rasa-name">{result.rasa_name}</span>
            <span className="rasa-conf">{rasaPct}%</span>
          </>
        ) : (
          <span className="muted">No face detected for expression tracking.</span>
        )}
      </div>
    </div>
  );
}
