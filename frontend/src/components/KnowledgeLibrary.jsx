import { useEffect, useState } from "react";
import { fetchMudras } from "../api";

export default function KnowledgeLibrary() {
  const [mudras, setMudras] = useState([]);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchMudras()
      .then(setMudras)
      .catch((err) => setError(err.message || String(err)));
  }, []);

  return (
    <div className="knowledge-library">
      <h2>Mudra Library</h2>
      <p className="muted">
        Structured knowledge base entries used by the Story Interpretation module. "Live-recognizable"
        mudras are covered by the zero-shot geometric rule engine right now; the rest become
        recognizable once you record training samples for them.
      </p>
      {error && <p className="error-text">{error}</p>}
      <div className="mudra-grid">
        {mudras.map((m) => (
          <div className="mudra-card" key={m.id}>
            <div className="mudra-card-header">
              <h3>{m.name}</h3>
              {m.supported_by_rule_engine ? (
                <span className="tag tag-supported">Live-recognizable</span>
              ) : (
                <span className="tag tag-pending">Needs training data</span>
              )}
            </div>
            {m.sanskrit && <p className="sanskrit">{m.sanskrit}</p>}
            <p>{m.description}</p>
            <p className="meanings">
              <strong>Depicts:</strong> {m.meanings.join(", ")}
            </p>
            {m.story_usage && <p className="story-usage">{m.story_usage}</p>}
          </div>
        ))}
      </div>
    </div>
  );
}
