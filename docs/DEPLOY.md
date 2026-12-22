# Deploy to Hugging Face Spaces (free, Docker)

Everything in the repo is ready: `Dockerfile`, `requirements.txt`, and the `README.md` front matter (`sdk: docker`, `app_port: 7860`).
These steps need **your** Hugging Face account and tokens; keep tokens out of chat and out of the repo.

## 0. Before anything: rotate the Gemini key
The current key was displayed once in a tool output during development. Create a new one in Google AI Studio and use only the new one below.

## 1. Create the Space
1. Sign in at https://huggingface.co → **New → Space**.
2. Name: `twinops`, SDK: **Docker** (blank template), Hardware: **CPU basic (free)**, Visibility: **Public**.
3. In the Space → **Settings → Variables and secrets → New secret**: name `GEMINI_API_KEY`, value = the **new** key.
   Optional variables: `TWINOPS_LLM_BUDGET=300` (server-wide cap on Gemini calls so judges cannot drain your free quota),
   `TWINOPS_MIN_INTERVAL=4.5`.

## 2. Push the code
Create a **write** access token at https://huggingface.co/settings/tokens, then from the project folder:

```powershell
git init -b main
git add Dockerfile .dockerignore .gitignore README.md requirements.txt twinops tests docs results
git commit -m "TwinOps: multi-agent incubator-fleet operator"
git remote add space https://huggingface.co/spaces/<your-hf-username>/twinops
git push space main
```
When Git asks for a password, paste the HF token (username = your HF username). Do not commit `.env*` files.

## 3. Verify
- The Space builds (a few minutes). Open `https://<your-hf-username>-twinops.hf.space`.
- `GET /api/health` should return `"gemini_configured": true`.
- In the dashboard pick `cylinder_depletion@CYL-A`, Agents = **Gemini agents**, press Play. If the page says Gemini is unavailable,
  check the secret name and the Space logs.

## 4. Public GitHub repo (also required for judges)
Create an empty public repo on GitHub, then:

```powershell
git remote add origin https://github.com/<your-username>/twinops.git
git push origin main
```

## Notes
- The free Space sleeps after inactivity and cold-starts in ~30 s; open it once just before recording the video and before the deadline.
- Each browser gets its own simulation session; Gemini usage is capped by `TWINOPS_LLM_BUDGET`, after which sessions fall back to the rule-based baseline and say so on screen.
- Local Docker test: start Docker Desktop, then `docker build -t twinops . ; docker run -p 7860:7860 -e GEMINI_API_KEY=... twinops`.
