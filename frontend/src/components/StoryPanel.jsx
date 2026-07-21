export default function StoryPanel({ story, onReset, canReset }) {
  const active = Boolean(story?.active_story_id);

  return (
    <div className="panel story-panel">
      <div className="story-panel-header">
        <h2>Story Tracking</h2>
        {canReset && (
          <button className="btn btn-reset" onClick={onReset}>
            Reset Story
          </button>
        )}
      </div>

      {!active && (
        <p className="muted">
          Perform the opening gesture of a practice story (see the Story Library tab) and the
          platform will start narrating it here as you go.
        </p>
      )}

      {active && (
        <>
          <div className="story-progress-row">
            <span className="story-title">{story.active_story_title}</span>
            <span className="story-step-count">
              Step {Math.min(story.step_index + (story.completed ? 0 : 1), story.total_steps)}/{story.total_steps}
            </span>
          </div>
          <div className="confidence-bar-track">
            <div
              className="confidence-bar-fill story-progress-fill"
              style={{ width: `${(story.step_index / story.total_steps) * 100}%` }}
            />
          </div>

          {story.guidance && <div className="guidance-banner">{story.guidance}</div>}

          {story.completed && <div className="story-complete-banner">Story complete! 🎉</div>}

          {story.transcript.length > 0 && (
            <div className="story-transcript">
              {story.transcript.map((line, i) => (
                <p key={i} className="story-transcript-line">
                  {line}
                </p>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}
