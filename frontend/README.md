# CustomerIQ frontend

React + TypeScript dashboard built with Vite. It calls the FastAPI backend directly.

## Local development

```powershell
npm install
npm run dev
```

Development mode defaults to the local API at `http://127.0.0.1:8000`. Override `VITE_API_BASE_URL` in a local env file only if you need a different backend.

## Production build

```powershell
npm run build
```

## Deploy to Vercel

Set the Vercel project root directory to `frontend`, use `npm run build` and `dist`, and configure `VITE_API_BASE_URL` as `https://ai-powered-customer-intelligence.onrender.com`. On Render, set the backend root to the repository root, health check path to `/health`, and `CORS_ALLOWED_ORIGINS` to the Vercel site origin; then redeploy. The backend Dockerfile uses Render's `PORT` environment variable. `vercel.json` contains the SPA fallback rewrite.
