# Vision Assistant Client (React PWA)

## Run

```bash
npm install
npm run dev
```

App runs by default on `http://localhost:5173`.

## Live WebSocket Mode

- Start backend on port `8000`.
- In the UI, set API Base URL (default is `http://127.0.0.1:8000`).
- Click `Start Camera`, then `Start Live WS`.
- Voice alerts are spoken in-browser and prioritize danger alerts first.

## HTTPS On Phone (ngrok)

When testing on mobile, camera permission usually requires HTTPS.

1. Start local servers:

```bash
# terminal 1 (repo root)
uvicorn server.main:app --reload --host 0.0.0.0 --port 8000

# terminal 2
cd client
npm run dev -- --host 0.0.0.0 --port 5173
```

2. Start ngrok tunnels from repo root:

```bash
ngrok start --all --config scripts/ngrok.yml
```

3. Open the ngrok HTTPS frontend URL on your phone.
4. In the app, set API Base URL to the ngrok HTTPS backend URL.

## Build PWA

```bash
npm run build
npm run preview
```

Set API URL from the app UI (defaults to `http://127.0.0.1:8000`).
