# Deploy to Render (free, Docker)

Hugging Face Docker Spaces now require a paid plan to create, so the live demo targets Render's free web service.
`render.yaml` and `Dockerfile` contain the whole configuration. Keep keys out of chat and out of the repo.

1. Rotate the Gemini key: create a new one in Google AI Studio and delete the old one.
2. Sign in at https://dashboard.render.com (GitHub login works) and give Render access to the `twinops` repository.
3. **New > Blueprint**, choose `twinops`. When asked for `GEMINI_API_KEY`, paste the **new** key. Apply.
4. Verify: `GET /api/health` returns `"gemini_configured": true`; then in the dashboard run `cylinder_depletion@CYL-A`
   with **Gemini agents**.

## Notes
- A free service spins down after 15 minutes without traffic and takes about a minute to wake. Open it before recording the
  video.
- `TWINOPS_LLM_BUDGET` caps Gemini calls per process (it resets on restart). After that, sessions fall back to the
  rule-based baseline and say so on screen.
- Without a key the app still runs, on the baseline only.
- Local Docker test: `docker build -t twinops .`, then `docker run -p 7860:7860 -e GEMINI_API_KEY=... twinops`.
