"""Optional standard-library client for a single JSON proposal per request."""
import json
import os
import time
import urllib.error
import urllib.request

from .base import LLMError, Reply, Request, Usage
from .providers import get_provider


class OpenAICompatClient:
    def __init__(self, *, provider="openai", model="", api_key=None, timeout=120, max_retries=0):
        self.name = provider
        self.provider = get_provider(provider)
        self.model = model or self.provider.default_model
        self._api_key = api_key or os.getenv(self.provider.api_key_env, "")
        self.timeout, self.max_retries = timeout, max_retries

    def available(self):
        if self.provider.requires_key and not self._api_key:
            return False, f"{self.provider.api_key_env} is not set"
        return True, ""

    def _payload(self, request, model):
        body = dict(model=model, stream=False, response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": request.instructions},
                              {"role": "user", "content": request.input}])
        if request.temperature is not None and (self.name, model) != ("openai", "gpt-6.2-sol"):
            body["temperature"] = request.temperature
        body[self.provider.max_tokens_field] = request.max_output_tokens
        return body

    def complete(self, request: Request) -> Reply:
        ok, why = self.available()
        if not ok:
            raise LLMError(why)
        model = request.model or self.model
        body = json.dumps(self._payload(request, model), ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = "Bearer " + self._api_key
        http = urllib.request.Request(self.provider.base_url + "/chat/completions", data=body, headers=headers)
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(http, timeout=self.timeout) as response:
                    data = json.load(response)
                return _reply(data, model)
            except urllib.error.HTTPError as exc:
                exc.close()
                if attempt >= self.max_retries or exc.code not in (408, 429, 500, 502, 503, 504):
                    raise LLMError(f"HTTP {exc.code}") from None
            except OSError:
                if attempt >= self.max_retries:
                    raise LLMError("model transport failure") from None
            except (AttributeError, KeyError, IndexError, TypeError, ValueError):
                raise LLMError("invalid model response") from None
            time.sleep(1)


def _reply(data, model):
    choice = data["choices"][0]
    text = choice["message"]["content"]
    if isinstance(text, list):
        text = "".join(p["text"] for p in text if p["type"] in ("text", "output_text"))
    if not isinstance(text, str):
        raise LLMError("missing model reply")
    info = data.get("usage") or {}
    prompt, output = int(info.get("prompt_tokens") or 0), int(info.get("completion_tokens") or 0)
    cached = info.get("prompt_cache_hit_tokens") or (info.get("prompt_tokens_details") or {}).get("cached_tokens")
    reasoning = (info.get("completion_tokens_details") or {}).get("reasoning_tokens")
    usage = Usage(prompt, output, int(info.get("total_tokens") or prompt+output), int(cached or 0), int(reasoning or 0))
    return Reply(text, usage, data.get("model") or model, choice.get("finish_reason") == "length")
