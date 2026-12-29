# CustomerIQ frontend

React + TypeScript dashboard built with Vite. It calls the FastAPI backend directly.

## Local development

```powershell
copy .env.example .env
npm install
npm run dev
```

Set `VITE_API_BASE_URL` in `.env` to the backend URL. The example uses `http://127.0.0.1:8000`; when unset, the app defaults to the production Render API.

## Production build

```powershell
npm run build
```

## Deploy to Vercel

Set the Vercel project root directory to `frontend`, use `npm run build` and `dist`, and configure `VITE_API_BASE_URL` as `https://ai-powered-customer-intelligence.onrender.com`. On the backend, set `CORS_ALLOWED_ORIGINS` to the Vercel site origin and redeploy. `vercel.json` contains the SPA fallback rewrite.
