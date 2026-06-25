# Vision Assistant Server (FastAPI)

## Setup

```bash
pip install -r requirements.txt
```

## Run

From the repository root:

```bash
uvicorn server.main:app --reload --host 0.0.0.0 --port 8000
```

## ngrok (HTTPS Tunnels)

To expose local frontend and backend over HTTPS for phone testing:

```bash
ngrok start --all --config scripts/ngrok.yml
```

Use the generated HTTPS URL for:
- frontend (open this in phone browser)
- backend (set in client API Base URL)

## API

- `GET /health`
- `POST /infer` with multipart form:
  - `file`: image file (`jpg/png`)
  - `sensitivity`: float (optional, default `1.0`)
  - `danger_only`: bool (optional, default `false`)
- `WS /ws/infer` for continuous inference:
  - Client message:
    - `type`: `frame`
    - `image`: base64 image data URL (`data:image/jpeg;base64,...`)
    - `sensitivity`: float
    - `danger_only`: bool
    - `voice_enabled`: bool
  - Server response:
    - `type`: `inference_result`
    - `detections`: sorted by threat score
    - `free_space`: left/center/right status
    - `alerts`: ordered TTS alerts (danger, scenario, navigation)
