import { useEffect, useState } from "react";
import { fetchHistory } from "../api";

const POLL_MS = 3000;

export default function HistoryPanel({ sessionId }) {
  const [records, setRecords] = useState([]);

  useEffect(() => {
    let cancelled = false;
    const poll = () => {
      fetchHistory(sessionId)
        .then((data) => {
          if (!cancelled) setRecords(data);
        })
        .catch(() => {});
    };
    poll();
    const id = setInterval(poll, POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [sessionId]);

  return (
    <div className="panel history-panel">
      <h2>Performance History</h2>
      {records.length === 0 && <p className="muted">No recognitions logged yet this session.</p>}
      {records.length > 0 && (
        <div className="table-scroll">
          <table className="history-table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Mudra</th>
                <th>Confidence</th>
                <th>Method</th>
              </tr>
            </thead>
            <tbody>
              {records.map((r) => (
                <tr key={r._id || `${r.mudra_id}-${r.timestamp}`}>
                  <td>{new Date(r.timestamp).toLocaleTimeString()}</td>
                  <td>{r.mudra_name}</td>
                  <td>{Math.round((r.confidence || 0) * 100)}%</td>
                  <td>{r.method}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
