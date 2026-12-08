# Putting PRAMANA online

The app is a single Docker service. Everything it needs (model, reference data, interface) is in this repository.

## 1. A permanent database (recommended, free)

Without a database URL the app uses a SQLite file. That works, but on a hosting service the file is wiped whenever the server restarts, so saved checks disappear. A free PostgreSQL database keeps them.

1. Create a free account at **neon.com** (no card needed) and create a project. Choose the Singapore region if it is offered.
2. Open **Connect** and copy the connection string. It looks like
   `postgresql://user:password@ep-xxxx.ap-southeast-1.aws.neon.tech/neondb?sslmode=require`.
3. Keep it private: anyone with this string can read and change the database.

On its first start the app creates the tables and loads the reference data (about 4,800 records and 96,000 district records). This takes under a minute and happens only once.

## 2. Host the app on Render (free)

1. Sign in at **render.com** with your GitHub account.
2. Choose **New → Blueprint**, select the repository **karthikkonasani01/PRAMANA** and press **Apply**. Render reads `render.yaml` and creates a web service called `pramana` (Docker, free plan, Singapore).
3. In the new service open **Environment**, add a variable named `DATABASE_URL` and paste the Neon connection string. Save. Render rebuilds the service.
4. The first build takes about 5–8 minutes. The app is then live at an address like `https://pramana-xxxx.onrender.com`.
5. Check that it works: open `https://<your-address>/api/health`. It should show `"status": "ok"` and `"engine": "postgresql"`.

Every push to the `main` branch redeploys the app automatically.

### Things to know about the free plan

- The service goes to sleep after 15 minutes without visits. The next visit wakes it in about a minute (Render shows a loading page). Before a demo, open the link a minute or two early.
- Render's Starter plan (about US$7 a month) keeps the service awake all the time. This is optional.
- With `DATABASE_URL` set, saved checks survive sleeps, restarts and redeploys.

## 3. Run it on your own computer

```bash
pip install -r requirements-lock.txt
uvicorn pramana.web.app:app
```

Open http://127.0.0.1:8000. To use the same online database locally, set `DATABASE_URL` first (Windows PowerShell: `$env:DATABASE_URL="postgresql://..."`).

With Docker:

```bash
docker build -t pramana .
docker run -p 8000:8000 -e DATABASE_URL="postgresql://..." pramana
```

## Other hosts

Any service that runs a Dockerfile works (Railway, Google Cloud Run, Azure Container Apps, Hugging Face Spaces). The container listens on the port given in the `PORT` environment variable (8000 by default) and needs about 400 MB of memory.
