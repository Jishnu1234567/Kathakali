import { useEffect, useState } from "react";
import { fetchStories } from "../api";

export default function StoryLibrary() {
  const [stories, setStories] = useState([]);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchStories()
      .then(setStories)
      .catch((err) => setError(err.message || String(err)));
  }, []);

  return (
    <div className="story-library">
      <h2>Story Library</h2>
      <p className="muted">
        Practice stories the platform can auto-detect and narrate as you perform. Start with a
        story's first mudra and the Live Session tab will begin tracking it automatically — no
        menu needed. These are illustrative demo sequences authored for this platform, not
        verified excerpts from the classical Kathakali repertoire.
      </p>
      {error && <p className="error-text">{error}</p>}
      <div className="story-grid">
        {stories.map((s) => (
          <div className="story-card" key={s.id}>
            <h3>{s.title}</h3>
            <p className="story-disclaimer">{s.disclaimer}</p>
            <p className="story-sequence-label">Mudra sequence ({s.step_count} steps):</p>
            <ol className="story-sequence">
              {s.mudra_sequence.map((m, i) => (
                <li key={i}>{m}</li>
              ))}
            </ol>
          </div>
        ))}
      </div>
    </div>
  );
}
