"""LLM client abstraction for Anthropic, OpenAI, Google Gemini, Ollama, and custom providers."""

import json
import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Any

import anthropic
from google import genai
from google.genai import types as genai_types
import httpx
from json_repair import repair_json
import openai

from backend.model_catalog import CATALOG_BY_ID
from backend.models import LLMConfig, OllamaModel, OllamaModelInfo, OllamaModelsResponse, OllamaStatus

MISTRAL_BASE_URL = "https://api.mistral.ai/v1"

logger = logging.getLogger(__name__)

_TIMEOUT_ERRORS = (httpx.TimeoutException, anthropic.APITimeoutError, openai.APITimeoutError)


# Tokens per track (based on real-world testing; sonic mood+audio brackets average ~65)
TOKENS_PER_TRACK = 40
TOKENS_PER_TRACK_SONIC = 65

# Tokens per album for recommendation flow (artist, album, year, genres)
TOKENS_PER_ALBUM = 25


@dataclass
class LLMResponse:
    """Response from an LLM call."""

    content: str
    input_tokens: int
    output_tokens: int
    model: str
    local: bool = False  # Ollama or a custom endpoint: no per-token cost

    @property
    def total_tokens(self) -> int:
        """Total tokens used."""
        return self.input_tokens + self.output_tokens

    def estimated_cost(self) -> float:
        """Estimate cost in USD based on token usage."""
        if self.local:
            return 0.0
        return estimate_cost_for_model(self.model, self.input_tokens, self.output_tokens)


def estimate_cost_for_model(
    model: str, input_tokens: int, output_tokens: int, config: LLMConfig | None = None
) -> float:
    """Estimate cost in USD for a given model and token counts.

    Args:
        model: Model name (e.g., 'claude-haiku-4-5', 'gpt-4.1-mini')
        input_tokens: Estimated input token count
        output_tokens: Estimated output token count
        config: Optional LLMConfig to check for local providers

    Returns:
        Estimated cost in USD (0.0 for local providers)
    """
    costs = get_model_cost(model, config, input_tokens)
    input_cost = (input_tokens / 1_000_000) * costs["input"]
    output_cost = (output_tokens / 1_000_000) * costs["output"]
    return input_cost + output_cost


class RunawayReasoningError(RuntimeError):
    """A reasoning model spent its whole token limit before finishing the answer.

    Unlike an answer that is simply too long, this is incidental: the same prompt normally works the next time.
    """

    def __init__(self, message: str, input_tokens: int = 0, output_tokens: int = 0):
        super().__init__(message)
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


def _is_transient_llm_error(exc: Exception) -> bool:
    """True for rate limits, 5xx gateway errors, and transient network drops."""
    if isinstance(exc, (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError)):
        return True
    status = getattr(exc, "status_code", None)
    if status in (429, 500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("rate limit", "overloaded", "503", "502", "504", "429", "temporarily unavailable"))


def _text_content(content: Any) -> str:
    """Answer text from a chat message. Reasoning models (Mistral 5) return a list of parts:
    {"type": "thinking", ...} and {"type": "text", "text": ...}; only the text parts are the answer."""
    if content is None:
        return ""
    if isinstance(content, str):
        return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    parts = []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else getattr(part, "type", None)
        text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
        if kind == "text" and isinstance(text, str):
            parts.append(text)
    return re.sub(r"<think>.*?</think>", "", "".join(parts), flags=re.DOTALL).strip()


class LLMClient:
    """Unified LLM client for Anthropic, OpenAI, Gemini, Ollama, and custom providers."""

    def __init__(self, config: LLMConfig):
        """Initialize LLM client.

        Args:
            config: LLM configuration with provider and API key
        """
        self.config = config
        self.provider = config.provider
        self._client: Any = None

        timeout = config.request_timeout
        if config.provider == "anthropic":
            self._client = anthropic.Anthropic(api_key=config.api_key, timeout=timeout)
        elif config.provider == "openai":
            self._client = openai.OpenAI(api_key=config.api_key, timeout=timeout)
        elif config.provider == "gemini":
            self._client = genai.Client(
                api_key=config.api_key,
                http_options=genai_types.HttpOptions(timeout=timeout * 1000),  # milliseconds
            )
        elif config.provider == "mistral":
            # Mistral's API is OpenAI-compatible
            self._client = openai.OpenAI(api_key=config.api_key, base_url=MISTRAL_BASE_URL, timeout=timeout)
        elif config.provider == "custom":
            # Custom OpenAI-compatible endpoint
            self._client = openai.OpenAI(
                api_key=config.api_key or "not-needed",  # Use configured key or placeholder
                base_url=config.custom_url,
                timeout=timeout,
            )
        # Note: Ollama uses httpx directly, no persistent client needed

    def _complete_anthropic(
        self, prompt: str, system: str, model: str, effort: str | None = None, json_mode: bool = False
    ) -> LLMResponse:
        """Make a completion request to Anthropic."""
        logger.info("Calling Anthropic API with %d char prompt", len(prompt))
        kwargs: dict[str, Any] = {}
        entry = CATALOG_BY_ID.get(model)
        if entry and entry.effort:
            kwargs["output_config"] = {"effort": effort or entry.effort}
        response = self._client.messages.create(
            model=model,
            max_tokens=16000,  # Includes thinking tokens on models that think
            system=system,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        logger.debug("Anthropic response received")

        if response.stop_reason == "refusal":
            raise RuntimeError(f"{model} declined this request; try rephrasing or another model")
        if response.stop_reason == "max_tokens":
            logger.warning("Anthropic response truncated (max_tokens) for %s", model)
            raise RuntimeError(f"{model} response was truncated (hit max_tokens); try fewer tracks")

        # Skip thinking blocks
        content = "".join(block.text for block in response.content if block.type == "text")
        return LLMResponse(
            content=content,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=model,
        )

    def _complete_openai(
        self, prompt: str, system: str, model: str, effort: str | None = None, json_mode: bool = False
    ) -> LLMResponse:
        """Make a completion request to OpenAI or custom OpenAI-compatible endpoint."""
        logger.info("Calling OpenAI-compatible API with %d char prompt", len(prompt))
        kwargs: dict[str, Any] = {}
        if self.provider == "openai":
            # Reasoning models reject max_tokens
            kwargs["max_completion_tokens"] = 16000
            entry = CATALOG_BY_ID.get(model)
            if entry and entry.effort:
                kwargs["reasoning_effort"] = effort or entry.effort
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
        else:
            kwargs["max_tokens"] = 8192
            # Fork addition: Mistral reasoning models (Mistral 5) take reasoning_effort low/medium/high/max
            entry = CATALOG_BY_ID.get(model)
            if self.provider == "mistral":
                if entry and entry.effort:
                    kwargs["reasoning_effort"] = (
                        effort if effort in ("low", "medium", "high", "max") else entry.effort
                    )
                    kwargs["max_tokens"] = 32000  # thinking counts towards the limit; a 25-track mix has used 15,000
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
        response = self._client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            **kwargs,
        )
        logger.debug("OpenAI-compatible response received")

        if not getattr(response, "choices", None):
            raise RuntimeError(f"{model} returned no choices")
        choice = response.choices[0]
        # Use getattr for safe token access (custom providers may omit usage)
        input_tokens = getattr(response.usage, "prompt_tokens", 0) if response.usage else 0
        output_tokens = getattr(response.usage, "completion_tokens", 0) if response.usage else 0
        if getattr(choice, "finish_reason", None) == "length":
            logger.warning("OpenAI-compatible response truncated (finish_reason=length) for %s: %d output tokens, "
                           "%d chars of answer", model, output_tokens, len(_text_content(choice.message.content)))
            message = f"{model} response was truncated (hit token limit); try fewer tracks"
            if "reasoning_effort" in kwargs:
                raise RunawayReasoningError(message, input_tokens, output_tokens)
            raise RuntimeError(message)

        content = _text_content(choice.message.content)
        return LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=model,
        )

    def _complete_gemini(
        self, prompt: str, system: str, model: str, effort: str | None = None,
        max_retries: int = 3, json_mode: bool = False,
    ) -> LLMResponse:
        """Make a completion request to Google Gemini with retry logic.

        Gemini 2.5 models have a known issue where responses can be truncated
        due to internal "thinking" consuming output tokens. We retry on
        truncation (MAX_TOKENS finish reason) or empty responses.
        """
        last_error = None
        input_tokens = output_tokens = 0
        # Gemini 3 models think at length by default; 2.x models take a token budget instead of a level
        version = re.match(r"gemini-(\d+)", model)
        thinking = (
            genai_types.ThinkingConfig(thinking_level=effort) if effort and version and int(version[1]) >= 3 else None
        )
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system,
            "thinking_config": thinking,
        }
        if json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"

        for attempt in range(max_retries):
            logger.info("Calling Gemini API (attempt %d/%d) with %d char prompt",
                       attempt + 1, max_retries, len(prompt))

            try:
                response = self._client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(**cfg_kwargs),
                )
            except Exception as e:
                if _is_transient_llm_error(e) and attempt + 1 < max_retries:
                    last_error = str(e)
                    delay = (2 ** attempt) + random.uniform(0.1, 0.6)
                    logger.warning("Gemini transient error (attempt %d/%d): %s; retrying in %.1fs",
                                   attempt + 1, max_retries, e, delay)
                    time.sleep(delay)
                    continue
                raise

            # Check finish reason
            finish_reason = None
            if response.candidates:
                finish_reason = response.candidates[0].finish_reason

            # Extract content
            usage = response.usage_metadata
            content = response.text if response.text else ""
            # Reasoning ("thinking") tokens are billed as output but reported separately, and retried
            # attempts are billed too, so all of it is added up
            reasoning = (usage.thoughts_token_count or 0) if usage else 0
            input_tokens += (usage.prompt_token_count or 0) if usage else 0
            output_tokens += ((usage.candidates_token_count or 0) if usage else 0) + reasoning

            logger.info("Gemini response: %d chars, finish_reason=%s, output_tokens=%d (%d reasoning)",
                       len(content), finish_reason, usage.candidates_token_count if usage else 0, reasoning)

            # Check for truncation or empty response
            if finish_reason == genai_types.FinishReason.MAX_TOKENS:
                logger.warning("Gemini response truncated (MAX_TOKENS), attempt %d/%d",
                             attempt + 1, max_retries)
                last_error = "Response truncated due to MAX_TOKENS"
                if attempt + 1 < max_retries:
                    time.sleep((2 ** attempt) + random.uniform(0.1, 0.5))
                continue

            if not content or len(content.strip()) < 10:
                logger.warning("Gemini returned empty/minimal response, attempt %d/%d",
                             attempt + 1, max_retries)
                last_error = "Empty or minimal response"
                if attempt + 1 < max_retries:
                    time.sleep((2 ** attempt) + random.uniform(0.1, 0.5))
                continue

            # Success - return the response
            return LLMResponse(
                content=content,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model=model,
            )

        # All retries exhausted
        raise RuntimeError(f"Gemini API failed after {max_retries} attempts: {last_error}")

    def _complete_ollama(
        self, prompt: str, system: str, model: str, effort: str | None = None, json_mode: bool = False
    ) -> LLMResponse:
        """Make a completion request to Ollama.

        Args:
            prompt: User prompt
            system: System prompt
            model: Model name (e.g., "llama3:8b")

        Returns:
            LLMResponse with content and token counts
        """
        logger.info("Calling Ollama API with %d char prompt", len(prompt))
        ollama_url = self.config.ollama_url.rstrip("/")

        with httpx.Client(timeout=self.config.request_timeout) as client:
            response = client.post(
                f"{ollama_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "system": system,
                    "stream": False,
                    # Ollama otherwise uses its small default context and silently drops the
                    # start of prompts sized for the model's full context window
                    "options": {"num_ctx": self.config.ollama_context_window},
                },
            )
            response.raise_for_status()
            data = response.json()

        logger.debug("Ollama response received")

        # Older Ollama versions put reasoning models' thinking inline
        content = re.sub(r"<think>.*?</think>", "", data.get("response", ""), flags=re.DOTALL).strip()
        # Ollama returns token counts in the response
        # prompt_eval_count is input tokens, eval_count is output tokens
        input_tokens = data.get("prompt_eval_count", 0)
        output_tokens = data.get("eval_count", 0)

        # Check for empty response (common with small context windows)
        if not content or len(content.strip()) < 2:
            logger.warning("Ollama returned empty response. Input tokens: %d", input_tokens)
            raise RuntimeError(
                "Ollama returned an empty response. This may happen if the context "
                "window is too small for the request. Try reducing the number of "
                "tracks sent to AI or using a model with a larger context window."
            )

        return LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=model,
        )

    def _complete(
        self, prompt: str, system: str, model: str, effort: str | None = None, json_mode: bool = False
    ) -> LLMResponse:
        """Make a completion request to the configured provider with retries for transient failures.

        effort ("low", "medium", "high") overrides the model's reasoning effort where the model supports one.
        """
        complete = {
            "anthropic": self._complete_anthropic,
            "openai": self._complete_openai,
            "custom": self._complete_openai,
            "mistral": self._complete_openai,
            "gemini": self._complete_gemini,
            "ollama": self._complete_ollama,
        }.get(self.provider)
        if not complete:
            raise ValueError(f"Unknown provider: {self.provider}")
        if not model:
            # Otherwise the provider gets an empty model name and returns a cryptic error
            raise RuntimeError("No AI model is set. Choose one in Settings.")
        cloud_names = {"anthropic": "Anthropic", "openai": "OpenAI", "gemini": "Gemini", "mistral": "Mistral"}
        if self.provider in cloud_names and not self.config.api_key:
            raise RuntimeError(f"No API key is set for {cloud_names[self.provider]}. Add one in Settings.")

        extra = {"json_mode": True} if json_mode else {}
        response = None
        runaway: RunawayReasoningError | None = None
        for attempt in range(3):
            try:
                response = complete(prompt, system, model, effort, **extra)
                break
            except RunawayReasoningError as e:
                if runaway or attempt == 2:
                    raise
                runaway = e
                logger.warning("%s used up its token limit without finishing; trying once more", model)
            except _TIMEOUT_ERRORS as e:
                seconds = self.config.request_timeout
                waited = f"{seconds} seconds" if seconds < 120 else f"{seconds / 60:g} minutes"
                raise RuntimeError(
                    f"The AI didn't respond within {waited}. Raise Request Timeout in "
                    "Settings, or send fewer tracks to the AI."
                ) from e
            except Exception as e:
                if _is_transient_llm_error(e) and attempt < 2 and self.provider != "gemini":
                    delay = (2 ** attempt) + random.uniform(0.1, 0.6)
                    logger.warning("%s transient error (attempt %d/3): %s; retrying in %.1fs",
                                   self.provider, attempt + 1, e, delay)
                    time.sleep(delay)
                    continue
                raise
        assert response is not None
        if runaway:
            # The cut-off answer is billed too
            response.input_tokens += runaway.input_tokens
            response.output_tokens += runaway.output_tokens
        response.local = self.provider in ("ollama", "custom")
        return response

    def analyze(self, prompt: str, system: str, effort: str | None = None, json_mode: bool = False) -> LLMResponse:
        """Use the analysis model for understanding tasks."""
        model = self.config.model_analysis
        return self._complete(prompt, system, model, effort, json_mode=json_mode)

    def generate(self, prompt: str, system: str, json_mode: bool = False) -> LLMResponse:
        """Use the generation model for track selection.

        If smart_generation is enabled, uses the analysis model instead.
        """
        if self.config.smart_generation:
            model = self.config.model_analysis
        else:
            model = self.config.model_generation
        return self._complete(prompt, system, model, json_mode=json_mode)

    def _extract_json_bounds(self, content: str) -> str | None:
        """Extract the first valid JSON array or object from content with extra text.

        Skips incidental bracketed text in prose like "Here are [25] tracks: [{...}]".
        """
        fallback: str | None = None
        i = 0
        n = len(content)
        while i < n:
            if content[i] not in ("[", "{"):
                i += 1
                continue
            start_idx = i
            open_char = content[i]
            close_char = "]" if open_char == "[" else "}"
            depth = 0
            in_string = False
            escape_next = False
            matched_end = -1
            for j in range(start_idx, n):
                c = content[j]
                if escape_next:
                    escape_next = False
                    continue
                if c == "\\" and in_string:
                    escape_next = True
                    continue
                if c == '"' and not escape_next:
                    in_string = not in_string
                    continue
                if in_string:
                    continue
                if c == open_char:
                    depth += 1
                elif c == close_char:
                    depth -= 1
                    if depth == 0:
                        matched_end = j
                        break
            if matched_end != -1:
                candidate = content[start_idx : matched_end + 1]
                if fallback is None:
                    fallback = candidate
                try:
                    parsed = json.loads(candidate)
                    # Prefer structured objects/arrays over trivial bracketed prose like [25]
                    if isinstance(parsed, dict) or (isinstance(parsed, list) and any(isinstance(x, (dict, list)) for x in parsed)):
                        return candidate
                except json.JSONDecodeError:
                    pass
                i = matched_end + 1
            else:
                i += 1
        return fallback

    def parse_json_response(self, response: LLMResponse) -> Any:
        """Parse JSON from LLM response, handling common issues."""
        content = response.content.strip()

        # Check for empty response first
        if not content:
            raise ValueError(
                "LLM returned an empty response. This may happen if the context "
                "window is too small. Try reducing 'Max Tracks to AI' in filters."
            )

        # Try to extract JSON from markdown code blocks
        # Prefer ```json blocks first, then fall back to any code block
        json_match = re.search(r"```json\s*\n?(.*?)```", content, re.DOTALL | re.IGNORECASE)
        if json_match:
            content = json_match.group(1).strip()
        else:
            # Fall back to first code block if no json block found
            match = re.search(r"```(?:\w+)?\s*\n?(.*?)```", content, re.DOTALL)
            if match:
                content = match.group(1).strip()

        # Replace curly/smart quotes with straight quotes (common LLM issue)
        content = content.replace("\u201c", '"').replace("\u201d", '"')
        content = content.replace("\u2018", "'").replace("\u2019", "'")

        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            original_error = e

            # Strategy 1: Extract the JSON block from surrounding prose
            extracted = self._extract_json_bounds(content)
            if extracted:
                try:
                    return json.loads(extracted)
                except json.JSONDecodeError:
                    pass  # Continue to next strategy

            # Strategy 2: Use json-repair library to fix common LLM JSON issues
            try:
                repaired = repair_json(content, return_objects=True)
                if isinstance(repaired, (dict, list)):
                    logger.debug("JSON repair succeeded for malformed LLM response")
                    return repaired
            except Exception:
                pass  # Fall through to error

            # All strategies failed - report original error
            preview = content[:200] + "..." if len(content) > 200 else content
            raise ValueError(
                f"Failed to parse LLM response as JSON: {original_error}\n"
                f"Response preview: {preview}"
            )


# Global client instance
_llm_client: LLMClient | None = None


def get_llm_client() -> LLMClient | None:
    """Get the current LLM client instance."""
    return _llm_client


def init_llm_client(config: LLMConfig) -> LLMClient:
    """Initialize or reinitialize the LLM client."""
    global _llm_client
    _llm_client = LLMClient(config)
    return _llm_client


def get_max_tracks_for_model(
    model: str, buffer_percent: float = 0.10, config: LLMConfig | None = None
) -> int:
    """Calculate max tracks that can be sent to a model.

    Args:
        model: Model name
        buffer_percent: Buffer to leave (default 10%)
        config: Optional LLMConfig for local provider context window lookup

    Returns:
        Maximum number of tracks (0 = no practical limit)
    """
    context_limit = get_model_context_limit(model, config)
    usable_tokens = int(context_limit * (1 - buffer_percent))

    # Reserve ~1000 tokens for system prompt and output
    available_for_tracks = usable_tokens - 1000

    max_tracks = available_for_tracks // TOKENS_PER_TRACK
    return max(100, max_tracks)  # Minimum 100 tracks


def get_max_albums_for_model(
    model: str, buffer_percent: float = 0.10, config: LLMConfig | None = None
) -> int:
    """Calculate max albums that can be sent to a model.

    Args:
        model: Model name
        buffer_percent: Buffer to leave (default 10%)
        config: Optional LLMConfig for local provider context window lookup

    Returns:
        Maximum number of albums (minimum 100)
    """
    context_limit = get_model_context_limit(model, config)
    usable_tokens = int(context_limit * (1 - buffer_percent))

    # Reserve ~1000 tokens for system prompt and output
    available_for_albums = usable_tokens - 1000

    max_albums = available_for_albums // TOKENS_PER_ALBUM
    return max(100, max_albums)


def get_model_context_limit(model: str, config: LLMConfig | None = None) -> int:
    """Get the context limit for a model in tokens.

    Args:
        model: Model name
        config: Optional LLMConfig for local provider context window lookup

    Returns:
        Context limit in tokens
    """
    # Check standard model limits first
    if model in CATALOG_BY_ID:
        return CATALOG_BY_ID[model].context

    # For local providers, use config-based context window
    if config:
        if config.provider == "custom":
            return config.custom_context_window
        if config.provider == "ollama":
            return config.ollama_context_window

    return 128_000  # Default fallback


def get_model_cost(
    model: str, config: LLMConfig | None = None, input_tokens: int = 0
) -> dict[str, float]:
    """Get cost per million tokens for a model.

    Args:
        model: Model name
        config: Optional LLMConfig to check for local providers
        input_tokens: Request size, for models with long-context pricing

    Returns:
        Dict with "input" and "output" cost per million tokens
    """
    # Local providers have zero cost
    if config and config.provider in ("ollama", "custom"):
        return {"input": 0.0, "output": 0.0}

    entry = CATALOG_BY_ID.get(model)
    if not entry:
        return {"input": 1.0, "output": 2.0}
    if entry.long_context_threshold and input_tokens > entry.long_context_threshold:
        return {"input": entry.long_input_cost, "output": entry.long_output_cost}
    return {"input": entry.input_cost, "output": entry.output_cost}


# =============================================================================
# Ollama API Functions
# =============================================================================


def list_ollama_models(ollama_url: str, timeout: float = 5.0) -> OllamaModelsResponse:
    """List available models from Ollama server.

    Args:
        ollama_url: Base URL of Ollama server (e.g., http://localhost:11434)
        timeout: Request timeout in seconds

    Returns:
        OllamaModelsResponse with models list or error
    """
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.get(f"{ollama_url.rstrip('/')}/api/tags")
            response.raise_for_status()
            data = response.json()

            models = []
            for model_data in data.get("models", []):
                models.append(OllamaModel(
                    name=model_data.get("name", ""),
                    size=model_data.get("size", 0),
                    modified_at=model_data.get("modified_at", ""),
                ))

            return OllamaModelsResponse(models=models)

    except httpx.ConnectError:
        return OllamaModelsResponse(
            error=f"Cannot reach Ollama at {ollama_url}"
        )
    except httpx.TimeoutException:
        return OllamaModelsResponse(
            error=f"Timeout connecting to Ollama at {ollama_url}"
        )
    except Exception as e:
        logger.exception("Error listing Ollama models")
        return OllamaModelsResponse(error=str(e))


def get_ollama_model_info(ollama_url: str, model_name: str, timeout: float = 5.0) -> OllamaModelInfo | None:
    """Get detailed info about an Ollama model including context window.

    Args:
        ollama_url: Base URL of Ollama server
        model_name: Name of the model (e.g., "llama3:8b")
        timeout: Request timeout in seconds

    Returns:
        OllamaModelInfo with context window, or None if not found
    """
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(
                f"{ollama_url.rstrip('/')}/api/show",
                json={"name": model_name}
            )
            response.raise_for_status()
            data = response.json()

            # Extract context window - check multiple sources in priority order
            context_window = 32768  # Default fallback
            context_detected = False

            # Priority 1: Check model_info for native context_length (most reliable)
            # Keys are like "qwen3.context_length", "llama.context_length", etc.
            model_info = data.get("model_info", {})
            for key, value in model_info.items():
                if key.endswith(".context_length") and isinstance(value, int):
                    context_window = value
                    context_detected = True
                    break

            # Priority 2: Check for explicit num_ctx in parameters or modelfile
            # (This overrides native context if user configured it)
            parameters = data.get("parameters", "")
            modelfile = data.get("modelfile", "")

            for line in (parameters + "\n" + modelfile).split("\n"):
                line = line.strip().lower()
                if "num_ctx" in line:
                    # Extract number from line like "num_ctx 8192" or "PARAMETER num_ctx 8192"
                    parts = line.split()
                    for i, part in enumerate(parts):
                        if part == "num_ctx" and i + 1 < len(parts):
                            try:
                                context_window = int(parts[i + 1])
                                context_detected = True
                                break
                            except ValueError:
                                pass

            # Get parameter size from details
            details = data.get("details", {})
            parameter_size = details.get("parameter_size")

            return OllamaModelInfo(
                name=model_name,
                context_window=context_window,
                context_detected=context_detected,
                parameter_size=parameter_size,
            )

    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            return None
        logger.exception("Error getting Ollama model info")
        return None
    except Exception:
        logger.exception("Error getting Ollama model info")
        return None


def get_ollama_status(ollama_url: str, timeout: float = 5.0) -> OllamaStatus:
    """Check Ollama connection status.

    Args:
        ollama_url: Base URL of Ollama server
        timeout: Request timeout in seconds

    Returns:
        OllamaStatus with connection status and model count
    """
    models_response = list_ollama_models(ollama_url, timeout)

    if models_response.error:
        return OllamaStatus(
            connected=False,
            model_count=0,
            error=models_response.error,
        )

    model_count = len(models_response.models)
    if model_count == 0:
        return OllamaStatus(
            connected=True,
            model_count=0,
            error="Connected but no models installed. Run `ollama pull llama3`",
        )

    return OllamaStatus(
        connected=True,
        model_count=model_count,
        error=None,
    )
