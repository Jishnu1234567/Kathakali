import { useMemo, useState } from "react";
import LiveView from "./components/LiveView";
import RecognitionPanel from "./components/RecognitionPanel";
import HistoryPanel from "./components/HistoryPanel";
import StoryPanel from "./components/StoryPanel";
import KnowledgeLibrary from "./components/KnowledgeLibrary";
import StoryLibrary from "./components/StoryLibrary";
import "./styles.css";

function makeSessionId() {
  if (crypto.randomUUID) return crypto.randomUUID();
  return `session-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

const EMPTY_STORY = {
  active_story_id: null,
  active_story_title: null,
  step_index: 0,
  total_steps: null,
  completed: false,
  subtitle: null,
  guidance: null,
  transcript: [],
};

export default function App() {
  const sessionId = useMemo(makeSessionId, []);
  const [tab, setTab] = useState("live");
  const [result, setResult] = useState(null);
  const [connected, setConnected] = useState(false);
  const [sendAction, setSendAction] = useState(null);

  const story = result?.story || EMPTY_STORY;

  return (
    <div className="app">
      <header className="app-header">
        <div>
          <h1>KalaVision AI</h1>
          <p className="subtitle">
            Intelligent Cultural Performance Recognition, Interpretation &amp; Management Platform
          </p>
        </div>
        <span className={`conn-badge ${connected ? "conn-on" : "conn-off"}`}>
          {connected ? "● Live" : "○ Offline"}
        </span>
      </header>

      <nav className="tabs">
        <button className={tab === "live" ? "tab active" : "tab"} onClick={() => setTab("live")}>
          Live Session
        </button>
        <button className={tab === "stories" ? "tab active" : "tab"} onClick={() => setTab("stories")}>
          Story Library
        </button>
        <button className={tab === "library" ? "tab active" : "tab"} onClick={() => setTab("library")}>
          Mudra Library
        </button>
      </nav>

      {tab === "live" && (
        <div className="live-grid">
          <div className="live-col">
            <LiveView
              sessionId={sessionId}
              onResult={setResult}
              onConnectionChange={setConnected}
              onSocketReady={setSendAction}
              result={result}
            />
          </div>
          <div className="side-col">
            <RecognitionPanel result={result} />
            <StoryPanel
              story={story}
              canReset={connected && Boolean(sendAction)}
              onReset={() => sendAction?.({ action: "reset_story" })}
            />
            <HistoryPanel sessionId={sessionId} />
          </div>
        </div>
      )}

      {tab === "stories" && <StoryLibrary />}
      {tab === "library" && <KnowledgeLibrary />}

      <footer className="app-footer">Session: {sessionId.slice(0, 8)}</footer>
    </div>
  );
}
