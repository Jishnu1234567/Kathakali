# KalaVision AI

An Intelligent Cultural Performance Recognition, Interpretation and Management Platform — a real-time Kathakali mudra (hand gesture) recognition, facial-expression-aware story narration, and performance management system, built as a working prototype of the four modules described in the project abstract.

## What's actually implemented, honestly

| Abstract module | Status |
|---|---|
| Video Capture & Pose Detection | **Fully working.** MediaPipe Holistic extracts 21-point hand, 33-point body pose, and 468-point face-mesh landmarks from each frame in real time. |
| Mudra Recognition | **Working for 8 mudras out of the box** via a geometric rule-based classifier (needs zero training data). **Trainable for more** via an included PyTorch MLP + data-collection pipeline — see [Training the deep learning model](#training-the-deep-learning-model). |
| Facial Expression (Rasa) Recognition | **Working for 5 of the 9 classical Navarasa** (Shanta, Hasya, Karuna, Raudra, Adbhuta) via a geometric rule engine over face-mesh ratios (mouth openness/curve, eyebrow raise, eye openness). This is the least mature module — see the caveat below. |
| Story Interpretation & Knowledge Management | **Fully working, plus story-sequence narration.** A structured JSON knowledge base maps each mudra/rasa to meanings; a **story engine** auto-detects which of 2 practice stories a performer is doing from their mudra sequence and streams narrated subtitles as they perform, combining mudra **and** expression. |
| Performance Management & Visualization | **Fully working.** A React dashboard shows the live camera feed, recognized mudra + expression, confidence scores, live subtitle/guidance captions overlaid on the video, story progress, and a performance history log, backed by FastAPI + MongoDB (or a local JSON fallback). |

### Story mode: narration + corrective guidance

This is the platform's storytelling layer, on top of raw gesture recognition:

- **Auto-detected narration.** No menu, no manual story selection. The first mudra you show that matches a practice story's opening step starts tracking that story for your session; each subsequent correct mudra streams the next subtitle line, like closed captions for the performance. Facial expression is checked too — if your expression doesn't match what the moment calls for, the subtitle still advances but appends a gentle tip (e.g. *"this moment calls for a Hasya expression"*).
- **Corrective guidance on a wrong gesture.** If the next mudra you show doesn't match what the active story expects, the platform does **not** just say "wrong" — it diagnoses *which* fingers are wrong (`ml/rule_classifier.py::diagnose_hand`) and shows specific guidance, e.g. *"Not quite — this step needs 'Pataka'. Extend your ring finger. Extend your little finger."*
- **Reset anytime** via the Reset Story button in the dashboard's Story Tracking panel.

**Story content disclaimer:** the 2 practice stories in `backend/app/data/stories.json` ("The Traveler and the River", "The Warrior's Resolve") are illustrative sequences **authored for this demo platform** to showcase the mudra-sequence → narration mechanism. They are **not** verified excerpts from the classical Kathakali repertoire (Attakatha) — don't present them as authentic classical stories without independent verification.

### Why "8 mudras / 5 rasas out of the box, trainable for more" instead of a single big deep model

There is no public labeled dataset of Kathakali mudras or facial rasas (unlike ASL, for which datasets exist). A deep classifier that claims to recognize the full mudra/rasa vocabulary "out of the box" would either be fabricated or badly overfit on a handful of self-recorded samples. Instead this project ships **two honest, complementary recognition paths** for hands, and one geometric path for the face:

1. **Hand rule engine** (`backend/app/ml/rule_classifier.py`) — classifies 8 clearly distinguishable Asamyukta Hastas (Pataka, Mushti, Shikharam, Kartarimukham, Soochi, Mukulam, Katakamukham, Chatura) directly from finger-joint angles and fingertip distances. No training required.
2. **Trainable hand MLP** (`backend/app/ml/model.py`) — a real PyTorch neural network trained on your own recorded landmark samples (same technique used for sign-language recognition). Used automatically ahead of the rule engine once trained. This is how you'd extend the system to Kapitham, Hamsapaksham, Ardhachandran, Trishulam, two-hand mudras, or other art forms (Mohiniyattam, Bharatanatyam, etc.).
3. **Face rule engine** (`backend/app/ml/face_expression.py`) — classifies 5 rasas from geometric ratios on the MediaPipe face mesh. **This is the roughest approximation in the platform**: facial geometry varies more between individuals than hand geometry, and the thresholds are reasonable defaults rather than values calibrated against a labeled dataset. Perform expressions in an exaggerated, theatrical way (as Kathakali performers do) for best results; tune `THRESHOLDS` in that file if it consistently misreads your face.

**Cultural accuracy note:** mudra/rasa meanings in the knowledge base are simplified, commonly-cited descriptions for demo purposes. Before using this for an academic submission or public-facing deployment, verify the interpretations against a Kalamandalam syllabus or a qualified Kathakali instructor.

## Architecture

```
KalaVision-AI/
├── backend/                  FastAPI + MediaPipe + PyTorch
│   ├── app/
│   │   ├── main.py           FastAPI app, WebSocket live-recognition endpoint
│   │   ├── config.py         Settings (Mongo URI, thresholds, CORS)
│   │   ├── knowledge_base.py Loads mudras/rasas/stories, builds interpretation text
│   │   ├── story_engine.py   Session-scoped story auto-detect, progress, guidance
│   │   ├── storage.py        MongoDB client with local-JSON fallback
│   │   ├── routers/          REST endpoints (knowledge base, history, stories)
│   │   ├── ml/
│   │   │   ├── landmarks.py          MediaPipe Holistic wrapper (hands + pose + face)
│   │   │   ├── rule_classifier.py    Zero-shot geometric mudra classifier + diagnose_hand()
│   │   │   ├── face_expression.py    Zero-shot geometric rasa (expression) classifier
│   │   │   ├── model.py              PyTorch MLP + checkpoint loader
│   │   │   └── classifier_service.py Combines rule engine + trained model
│   │   ├── data/
│   │   │   ├── knowledge_base.json   Mudra knowledge base (+ correction tips)
│   │   │   ├── rasas.json            Rasa (expression) knowledge base
│   │   │   └── stories.json          Practice story definitions
│   │   └── models/                   Trained checkpoints land here
│   └── scripts/
│       ├── collect_data.py   Webcam tool to record labeled training samples
│       └── train_model.py    Trains the MLP on collected samples
└── frontend/                 React (Vite) dashboard
    └── src/
        ├── App.jsx
        └── components/       LiveView, RecognitionPanel, StoryPanel, HistoryPanel,
                               KnowledgeLibrary, StoryLibrary
```

**Data flow:** browser webcam → JPEG frames over WebSocket → FastAPI decodes with OpenCV → MediaPipe extracts hand/face landmarks → mudra classifier (trained model if available, else rule engine) + rasa classifier → story engine matches against active/candidate stories → knowledge base generates interpretation text → subtitle/guidance/progress streamed back to the dashboard + mudra recognitions logged to MongoDB/local store.

## Prerequisites

- Python 3.11 (installed automatically during setup if you used this environment; otherwise [python.org](https://python.org))
- Node.js 18+ and npm
- A webcam
- MongoDB (optional — the app runs fine without it, using a local JSON file for history)

## Setup & run

### Backend

```powershell
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

The API is now at `http://localhost:8000` (docs at `/docs`). To use a real MongoDB instance instead of the local JSON fallback, copy `backend/.env.example` to `backend/.env` and set `KALAVISION_MONGODB_URI`.

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open the printed local URL (Vite defaults to `http://localhost:5173`, but will pick the next free port if that's taken), go to the **Live Session** tab, click **Start Camera**.

- To just test raw recognition: perform one of the 8 rule-engine mudras (see the **Mudra Library** tab for hand-shape reference).
- To try story narration: open the **Story Library** tab to see the two practice stories and their mudra sequences, then perform the first story's opening gesture (**Pataka**, flat open palm) in front of the camera — the **Story Tracking** panel and the caption overlay on the video will start narrating automatically. Try showing a *different* mudra than the expected next step to see the corrective guidance banner.

## Training the deep learning model

To go beyond the 8 rule-based mudras (or to improve accuracy on your specific hand/lighting), record your own samples and train the MLP:

```powershell
cd backend
.\venv\Scripts\activate

# Record ~100-200 samples per mudra (repeat for each mudra id in knowledge_base.json)
python scripts/collect_data.py --label pataka --samples 150
python scripts/collect_data.py --label kapitham --samples 150
...

# Train
python scripts/train_model.py --epochs 60
```

This writes `backend/app/models/mudra_mlp.pt` and `labels.json`. Restart the backend — the classifier service automatically prefers the trained model over the rule engine whenever its confidence clears the threshold (`KALAVISION_RECOGNITION_CONFIDENCE_THRESHOLD`, default 0.55).

## Known limitations

- Single-hand (Asamyukta Hasta) recognition only; two-hand (Samyukta Hasta) mudras like Anjali are listed in the knowledge base but not yet wired into the classifier.
- The rule engines (both hand and face) are distinguished by geometric heuristics, not by classical scholarly definitions or a validated labeled dataset — treat them as engineering approximations, with the face classifier being the rougher of the two (see caveat above).
- Story tracking state lives in server memory per session_id — it resets on a backend restart and isn't shared across multiple backend workers. Recognized-mudra history (the History panel) is persisted to MongoDB/local JSON as before; the story transcript itself is not currently persisted.
- Only 2 demo stories are authored, both built entirely from the 8 rule-recognizable mudras and 5 rule-recognizable rasas so they work without any training step.
- No authentication/multi-user session isolation — fine for a single-performer demo, not production-hardened.

## Future scalability (per the abstract)

The mudra/rasa knowledge base, rule engines, MLP pipeline, and story engine are all keyed by string IDs and are art-form-agnostic. Supporting Mohiniyattam, Bharatanatyam, Kuchipudi, Oppana, or Kathak means: (1) adding entries to `knowledge_base.json`/`rasas.json` under a new `category`, (2) collecting samples with `collect_data.py`, (3) retraining, and (4) authoring new `stories.json` sequences for that art form's repertoire — no architectural changes required.
