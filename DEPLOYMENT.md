# Deployment Guide (Vercel frontend + Railway backend)

## 1) GitHub push

```bash
git add .
git commit -m "Production deploy setup: Vercel frontend + Railway backend"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

If `origin` already exists:

```bash
git remote set-url origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

## 2) Railway deploy (backend / middleware)

1. Open Railway -> New Project -> Deploy from GitHub Repo.
2. Select this repository.
3. In service settings, set start command:
   `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Add environment variables:
   - `GROQ_API_KEY`
   - `GROQ_MODEL` (e.g. `openai/gpt-oss-120b`)
   - `CORS_ALLOW_ORIGINS` = `https://<your-vercel-domain>.vercel.app`
   - `CORS_ALLOW_ORIGIN_REGEX` = `https://.*\.vercel\.app`
5. Deploy and copy your backend URL, for example:
   `https://your-api-name.up.railway.app`
6. Test health:
   `GET https://your-api-name.up.railway.app/`

## 3) Frontend config update

Update `config.js` in this repo:

```js
window.VELORIA_CONFIG = {
  API_BASE: 'https://your-api-name.up.railway.app'
};
```

Commit and push this change.

## 4) Vercel deploy (frontend)

1. Open Vercel -> Add New Project -> Import Git Repository.
2. Select this repository.
3. Framework preset: `Other`.
4. Root directory: repository root.
5. Build command: empty.
6. Output directory: empty.
7. Deploy.

Vercel will use `vercel.json` and serve `index.html` as static frontend.

## 5) Final verification

1. Open Vercel URL.
2. Send a chat message.
3. In browser DevTools, verify requests go to Railway URL (`/analyze`, `/routine-plan`, `/weight-plan`).
4. If CORS error appears, ensure Railway `CORS_ALLOW_ORIGINS` exactly matches your Vercel production domain.

## Security note

Do not commit real secrets in `.env`. Keep secrets only in Railway environment variables.
