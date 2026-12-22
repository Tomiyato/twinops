"""Thin Gemini function-calling agent loop (google-genai). The terminal tool ends the loop with structured output."""
from __future__ import annotations

import os
import time
from typing import Callable

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")


class LLMError(RuntimeError):
    pass


class GeminiRunner:
    """Runs: system + user -> (tool calls)* -> terminal tool call. All steps are returned for tracing."""

    def __init__(self, api_key: str | None = None, model: str = MODEL, min_interval: float = 0.0):
        self.model, self.min_interval, self._last = model, min_interval, 0.0
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self._client = None
        if key:
            from google import genai
            self._client = genai.Client(api_key=key)

    @property
    def available(self) -> bool:
        return self._client is not None

    # overridable in tests ------------------------------------------------
    def _generate(self, contents, config):
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        delay, net_wait = 4.0, 0
        for attempt in range(40):
            try:
                self._last = time.time()
                return self._client.models.generate_content(model=self.model, contents=contents, config=config)
            except Exception as e:
                msg = str(e)
                if any(c in msg for c in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")) and attempt < 6:
                    time.sleep(delay)            # rate limit / overload: exponential backoff
                    delay = min(delay * 2, 60)
                    continue
                if any(c in msg for c in ("WinError", "getaddrinfo", "ConnectError", "ConnectTimeout", "Connection", "timed out", "disconnected", "RemoteProtocol", "ReadError", "ReadTimeout")) \
                        and net_wait < 1800:   # network down (e.g. laptop asleep): wait up to 30 min in total
                    time.sleep(30)
                    net_wait += 30
                    continue
                raise LLMError(msg) from e
        raise LLMError("too many retries")

    def run(self, system: str, user: str, tools: list[dict], terminal: dict, call_tool: Callable[[str, dict], dict],
            max_steps: int = 8) -> dict:
        """Returns {"result": terminal_args | None, "steps": [...], "usage_calls": n}."""
        from google.genai import types

        decls = [types.FunctionDeclaration(**s) for s in tools + [terminal]]
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=decls)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
        )
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=user)])]
        steps, n_calls = [], 0
        for _ in range(max_steps):
            resp = self._generate(contents, config)
            n_calls += 1
            cand = resp.candidates[0].content if resp.candidates else None
            fcs = list(resp.function_calls or [])
            if cand is not None:
                contents.append(cand)
            if not fcs:
                text = (resp.text or "").strip()
                steps.append({"type": "text", "text": text})
                contents.append(types.Content(role="user", parts=[types.Part.from_text(
                    text=f"Finish by calling the function '{terminal['name']}'.")]))
                continue
            replies = []
            for fc in fcs:
                args = dict(fc.args or {})
                if fc.name == terminal["name"]:
                    steps.append({"type": "final", "args": args})
                    return {"result": args, "steps": steps, "usage_calls": n_calls}
                out = call_tool(fc.name, args)
                steps.append({"type": "tool", "name": fc.name, "args": args, "result": out})
                replies.append(types.Part.from_function_response(name=fc.name, response={"result": out}))
            contents.append(types.Content(role="user", parts=replies))
        return {"result": None, "steps": steps, "usage_calls": n_calls}
