# Adaptive Phishing URL Detection — Frontend
```
npm install
npm run dev     # http://localhost:3000
```
## Structure
- `lib/types.ts` — API contract (mirror as Pydantic models in FastAPI)
- `lib/api/index.ts` — one `fetch` function per endpoint. Copy `.env.local.example` to `.env.local` and set `NEXT_PUBLIC_API_URL`
- `components/` — reusable UI; `app/` — routes
## Endpoint map
`POST /predict`, `GET /status`, `GET /drift/status`, `GET /drift/history`, `GET /drift/distributions`
The backend (`backend/app.py`) already allows CORS for `http://localhost:3000`.
Start it first: `uvicorn backend.app:app --reload --port 8000` (from the repo root).
## Security
Submitted URLs render as defanged text only. They are never links, iframes, or fetched by the frontend.
## Status
Built and connected to the API: Dashboard, URL Scanner, Drift Monitoring. Remaining pages show a placeholder.
Drift/status figures are sample data until the pipeline writes real logs; the banner on each page says so. Set `NEXT_PUBLIC_SHOW_SAMPLE_BANNER=false` to hide it later.
