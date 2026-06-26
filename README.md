# Vision Assistant
Existing assistive navigation technology for the visually impaired primarily relies on either simple obstacle detection or depth-only estimation, failing to provide the contextual, directional, and velocity-aware information necessary for safe, independent navigation in dynamic urban environments. 

**Vision Assistant** started as a depth-estimation and evaluation project, but the current implementation is a broader real-time vision assistant for visually impaired users. It combines object detection, motion awareness, free-space estimation, and audio signaling across a React PWA client, a FastAPI backend, and the original Streamlit workflow.

## Architecture
The process of processing frames involves the use of three parallel
engines that include:
YOLOv8 object detection, MiDaS single-image
depth estimation, and Lucas-Kanade (LK) sparse optical flow. 

These results are combined to generate ThreatScore, free space, and motion scenario
information, which are then fed into the confidence-weighted audio engine

![System Overview](/docs/architecture.png)

## Current Features

- Motion-aware object detection with distance, direction, and threat scoring.
- Free-space / path-status estimation for left, center, and right navigation cues.
- Audio signaling through priority-based TTS alerts for danger, scenario, and navigation updates.
- Custom mapping of COCO 80 classes to estimated Indian standard estimate (width in Feets)
- React PWA frontend for browser and phone use.
- FastAPI server with `/infer` and `/ws/infer` endpoints.
- Continuous WebSocket live inference for low-latency updates.
- Client-side bounding box drawing and result cards.
- Streamlit app for the original dashboard-style workflow.
- Rear-camera support, mobile permission handling, and ngrok HTTPS tunneling for phone testing (To be completed).
- Validation scripts and reports for NYU v2 depth and MOT17 motion experiments.

## Repository Layout

```text
vision-assistant/
├── client/        # React PWA app
├── server/        # FastAPI backend
├── scripts/       # Dataset, validation, and helper scripts
├── src/           # Core detector, audio, and Streamlit app code
├── datasets/      # Local datasets used for research/evaluation
├── results/       # Saved validation outputs and reports
└── weights/       # YOLO / model weights
```

## How to Run

### Backend

```bash
uvicorn server.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend

```bash
cd client
npm install
npm run dev
```

### Streamlit App

```bash
python -m streamlit run src/streamlit_app.py
```

## Research and Validation Work

The project also includes the scripts and outputs used to test the implementation against public datasets and edge cases. The goal was depth-estimation research first, then building it into a practical vision assistant with motion and alert logic:

- NYU v2 depth evaluation with focal-length experiments.
- MOT17 motion evaluation for movement-aware behavior.
- Reproducible 100-sample NYU splits for comparing runs.
- Separate JSON reports and summarized validation tables.
- Mobile camera and IP-stream experiments for phone use (upcoming).

## Notes

- The datasets used are to be installed and used locally, add them to the datasets folder.
- For phone testing, HTTPS access is usually required, so ngrok is used as a temporary tunnel.
- The repo contains both the original Streamlit workflow and the newer client/server architecture.
