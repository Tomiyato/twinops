FROM python:3.12-slim
# Run as a non-root user
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH PORT=7860
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user twinops ./twinops
EXPOSE 7860
# GEMINI_API_KEY comes from a host environment variable. Without it the app runs the rule-based baseline.
CMD ["sh", "-c", "uvicorn twinops.app:app --host 0.0.0.0 --port ${PORT}"]
