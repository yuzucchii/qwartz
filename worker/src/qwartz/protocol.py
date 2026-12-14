"""JSON Lines protocol between the Qwartz app and this worker.

docs/PROTOCOL.md is the specification; keep this module in step with it. Everything a request can get
wrong becomes a ProtocolError, which the server turns into an `error` event.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = 1

# Each role's commands, as (immediate, work) (PROTOCOL.md: Concurrency; Chat worker, Concurrency). Immediate
# commands are answered on the reader thread, even while work runs. Work commands run one at a time on the main
# thread; a second one while the first runs gets `busy`. Every role also takes `shutdown`. A command that isn't in
# the worker's own table, such as `chat` sent to the image worker, gets `unknown_command`.
ROLE_COMMANDS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "image": (
        frozenset({"hello", "models", "stats", "cancel"}),
        frozenset({"download", "load", "unload", "generate", "edit"}),
    ),
    "chat": (
        frozenset({"hello", "stats", "cancel"}),
        frozenset({"load", "unload", "chat"}),
    ),
}
SHUTDOWN = "shutdown"

QUANTIZE_CHOICES = (3, 4, 5, 6, 8)  # mflux.cli.defaults.defaults.QUANTIZE_CHOICES
COMPUTE_PRECISIONS = ("float16", "bfloat16")
IMAGE_SUFFIXES = frozenset({".png", ".webp", ".tif", ".tiff", ".jpg", ".jpeg"})
SEED_MAX = 2**32 - 1
MAX_SIDE = 4096

# The chat worker's `chat` (PROTOCOL.md: Chat worker, chat).
MESSAGE_ROLES = ("system", "user", "assistant", "tool")
CHAT_MAX_TOKENS = 32768  # max_tokens: 1 … this
CHAT_CONTEXT_MIN, CHAT_CONTEXT_MAX = 256, 131072  # context_limit's range


class ErrorCode(StrEnum):
    BAD_REQUEST = "bad_request"
    UNKNOWN_COMMAND = "unknown_command"
    BUSY = "busy"
    NOT_LOADED = "not_loaded"
    MODEL_MISSING = "model_missing"
    DOWNLOAD_FAILED = "download_failed"
    DISK_FULL = "disk_full"
    OOM = "oom"
    UNSUPPORTED = "unsupported"  # chat: tools for a model without tool calling, or a folder that needs custom code
    TOO_BIG = "too_big"  # chat: the model can't fit this Mac's GPU working set
    CONTEXT_FULL = "context_full"  # chat: the prompt is longer than context_limit (extra: prompt_tokens, limit)
    INTERNAL = "internal"


# Fields every event has (PROTOCOL.md: Transport). An event's own fields can't replace them.
ENVELOPE_FIELDS = frozenset({"v", "id", "event"})
# Fields an error event's extras can't use: the envelope, the error's own fields and error_event's request_id.
ERROR_RESERVED_FIELDS = ENVELOPE_FIELDS | {"code", "message", "request_id"}


def _refuse_reserved(fields: dict[str, Any], reserved: frozenset[str], what: str) -> None:
    """A programming error, refused loudly rather than overwriting the envelope or raising a TypeError later."""
    clash = sorted(reserved & fields.keys())
    if clash:
        raise ValueError(f"{what} can't set {', '.join(clash)}: the event has fields of that name.")


class ProtocolError(Exception):
    """A request the worker refuses. `extra` holds fields of the code's own that go into the error event next to
    `code` and `message` (`context_full`: `prompt_tokens` and `limit`). An extra named like a field the event
    already has is a ValueError here, at the raise site, where the server's handlers report it as `internal`."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        request_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        extra = dict(extra or {})
        _refuse_reserved(extra, ERROR_RESERVED_FIELDS, "ProtocolError extra")
        self.code = code
        self.message = message
        self.request_id = request_id
        self.extra = extra


@dataclass(frozen=True)
class Request:
    id: str
    cmd: str
    args: dict[str, Any]  # every field except v, id and cmd


def commands_for(role: str) -> frozenset[str]:
    """Every command a worker of this role takes: its immediate and work commands, and `shutdown`."""
    if role not in ROLE_COMMANDS:
        raise ValueError(f"unknown worker role {role!r}; expected one of {sorted(ROLE_COMMANDS)}")
    immediate, work = ROLE_COMMANDS[role]
    return immediate | work | {SHUTDOWN}


def _is_valid_unicode(text: str) -> bool:
    """False for a string holding a lone surrogate, which JSON escapes such as "\\ud800" can produce."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def decode_request(line: str | bytes, role: str = "image") -> Request:
    commands = commands_for(role)
    if isinstance(line, bytes):
        try:
            line = line.decode("utf-8")
        except UnicodeDecodeError:
            raise ProtocolError(ErrorCode.BAD_REQUEST, "Request is not valid UTF-8.") from None
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as e:
        raise ProtocolError(ErrorCode.BAD_REQUEST, f"Request is not valid JSON: {e.msg}.") from None
    except (ValueError, RecursionError) as e:  # JSON Python can't hold: too many integer digits, deep nesting
        raise ProtocolError(ErrorCode.BAD_REQUEST, f"Request can't be read: {e}.") from None
    if not isinstance(obj, dict):
        raise ProtocolError(ErrorCode.BAD_REQUEST, "Request must be a JSON object.")
    raw_id = obj.get("id")
    request_id = raw_id if isinstance(raw_id, str) and raw_id else None
    if request_id is not None and not _is_valid_unicode(request_id):
        # Every reply echoes the id, and encode_event can't write a lone surrogate: answer as if there were no id.
        raise ProtocolError(ErrorCode.BAD_REQUEST, 'Request "id" is not valid Unicode.')
    version = obj.get("v")
    if isinstance(version, bool) or version != PROTOCOL_VERSION:
        raise ProtocolError(
            ErrorCode.BAD_REQUEST,
            f"Unsupported protocol version {version!r}; this worker speaks v{PROTOCOL_VERSION}.",
            request_id,
        )
    if request_id is None:
        raise ProtocolError(ErrorCode.BAD_REQUEST, 'Request needs a non-empty string "id".')
    cmd = obj.get("cmd")
    if not isinstance(cmd, str):
        raise ProtocolError(ErrorCode.BAD_REQUEST, 'Request needs a string "cmd".', request_id)
    if cmd not in commands:
        raise ProtocolError(ErrorCode.UNKNOWN_COMMAND, f"Unknown command {cmd!r}.", request_id)
    args = {k: v for k, v in obj.items() if k not in ("v", "id", "cmd")}
    return Request(id=request_id, cmd=cmd, args=args)


def encode_event(event: str, request_id: str | None, /, **fields: Any) -> bytes:
    """One protocol line. json.dumps escapes newlines inside strings, so a message is always one line. A field
    named v, id or event is a ValueError: it would replace the envelope."""
    _refuse_reserved(fields, ENVELOPE_FIELDS, f"A {event!r} event")
    message = {"v": PROTOCOL_VERSION, "id": request_id, "event": event, **fields}
    text = json.dumps(message, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return (text + "\n").encode("utf-8")


def error_event(code: ErrorCode, message: str, request_id: str | None, /, **extra: Any) -> bytes:
    """An `error` event. `extra` adds the code's own fields after `code` and `message` (PROTOCOL.md: Errors). The
    parameters are positional-only so that an extra named code, message or request_id reaches the check below
    (a ValueError) instead of colliding with them (a TypeError)."""
    _refuse_reserved(extra, ERROR_RESERVED_FIELDS, "An error event's extra")
    return encode_event("error", request_id, code=str(code), message=message, **extra)


# Typed parameters --------------------------------------------------------------------------------


@dataclass(frozen=True)
class LoraSpec:
    path: str
    scale: float


@dataclass(frozen=True)
class CancelParams:
    target: str


@dataclass(frozen=True)
class DownloadParams:
    model: str
    checkpoint: str | None


@dataclass(frozen=True)
class LoadParams:
    model: str
    checkpoint: str | None
    quantize: int | None
    low_ram: bool
    compute_precision: str | None
    small_text_encoder: bool
    loras: tuple[LoraSpec, ...]


@dataclass(frozen=True)
class GenerateParams:
    prompt: str
    negative_prompt: str | None
    seed: int
    steps: int | None
    guidance: float | None
    width: int
    height: int
    init_image: str | None
    image_strength: float | None  # influence of init_image: 0 = none, 1 = most (mflux img2img semantics)
    scheduler: str | None
    output_path: str
    preview_every: int


@dataclass(frozen=True)
class EditParams:
    prompt: str
    negative_prompt: str | None
    seed: int
    steps: int | None
    guidance: float | None
    references: tuple[str, ...]
    mask_path: str | None
    auto_mask: str | None  # a text description of the region to repaint, not a bool
    strength: float  # amount of change to the first reference: 1 = start from pure noise (Qwen edit semantics)
    output_resolution: int
    width: int | None
    height: int | None
    use_kv_cache: bool
    use_step_cache: bool
    enhance_prompt: bool
    verify: bool
    verify_retries: int
    output_path: str
    preview_every: int


@dataclass(frozen=True)
class ChatLoadParams:
    model: str  # a chat model key: a built-in, or custom:<folder name>


@dataclass(frozen=True)
class SamplingParams:
    """A chat request's sampling overrides. None takes the model's default for this `think`."""

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None


@dataclass(frozen=True)
class ToolCall:
    """A past tool call in an assistant message. `arguments` is always a JSON object (PROTOCOL.md: chat)."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ChatMessage:
    role: str  # one of MESSAGE_ROLES
    content: str  # never None; "" when there is none
    reasoning_content: str | None = None  # assistant only
    tool_calls: tuple[ToolCall, ...] = ()  # assistant only
    tool_call_id: str | None = None  # tool messages only, where it is required


@dataclass(frozen=True)
class ChatParams:
    model: str
    messages: tuple[ChatMessage, ...]  # the whole transcript, oldest first; never empty
    tools: tuple[dict[str, Any], ...] | None  # OpenAI-style function objects, unchanged; None when none (or [])
    think: bool
    sampling: SamplingParams | None
    max_tokens: int
    context_limit: int
    cache_key: str | None


def parse_params(request: Request, role: str = "image") -> object | None:
    """Syntactic checks only. Rules that depend on the loaded model live in registry.check_*. `role` picks the
    command table the request was decoded with (`decode_request`): the same name can mean different work."""
    f = _Fields(request)
    cmd = request.cmd
    if cmd == "cancel":
        return CancelParams(target=f.string("target", required=True, non_empty=True))
    if role == "chat":
        return _parse_chat_params(f, cmd)
    if cmd == "download":
        return DownloadParams(model=f.string("model", required=True), checkpoint=f.checkpoint("checkpoint"))
    if cmd == "load":
        quantize = f.integer("quantize")
        if quantize is not None and quantize not in QUANTIZE_CHOICES:
            f.fail("quantize", f"must be one of {list(QUANTIZE_CHOICES)} or null")
        precision = f.string("compute_precision")
        if precision is not None and precision not in COMPUTE_PRECISIONS:
            f.fail("compute_precision", f"must be one of {list(COMPUTE_PRECISIONS)} or null")
        return LoadParams(
            model=f.string("model", required=True),
            checkpoint=f.checkpoint("checkpoint"),
            quantize=quantize,
            low_ram=f.boolean("low_ram", default=False),
            compute_precision=precision,
            small_text_encoder=f.boolean("small_text_encoder", default=False),
            loras=f.loras("loras"),
        )
    if cmd == "generate":
        init_image = f.path("init_image", must_exist=True)
        return GenerateParams(
            prompt=f.string("prompt", required=True, non_empty=True),
            negative_prompt=f.string("negative_prompt") or None,
            seed=f.integer("seed", required=True, minimum=0, maximum=SEED_MAX),
            steps=f.integer("steps", minimum=1),
            guidance=f.number("guidance", minimum=0.0),
            width=f.integer("width", default=1024, minimum=1, maximum=MAX_SIDE),
            height=f.integer("height", default=1024, minimum=1, maximum=MAX_SIDE),
            init_image=init_image,
            image_strength=f.number("image_strength", minimum=0.0, maximum=1.0),
            scheduler=f.string("scheduler"),
            output_path=f.output_path("output_path"),
            preview_every=f.integer("preview_every", default=0, minimum=0),
        )
    if cmd == "edit":
        references = f.path_list("references", must_exist=True)
        if not references:
            f.fail("references", "needs at least one image")
        return EditParams(
            prompt=f.string("prompt", required=True, non_empty=True),
            negative_prompt=f.string("negative_prompt") or None,
            seed=f.integer("seed", required=True, minimum=0, maximum=SEED_MAX),
            steps=f.integer("steps", minimum=1),
            guidance=f.number("guidance", minimum=0.0),
            references=references,
            mask_path=f.path("mask_path", must_exist=True),
            auto_mask=f.string("auto_mask", non_empty=True),
            strength=f.number("strength", default=1.0, minimum=0.0, maximum=1.0),
            output_resolution=f.integer("output_resolution", default=1024, minimum=1, maximum=MAX_SIDE),
            width=f.integer("width", minimum=1, maximum=MAX_SIDE),
            height=f.integer("height", minimum=1, maximum=MAX_SIDE),
            use_kv_cache=f.boolean("use_kv_cache", default=True),
            use_step_cache=f.boolean("use_step_cache", default=False),
            enhance_prompt=f.boolean("enhance_prompt", default=False),
            verify=f.boolean("verify", default=False),
            verify_retries=f.integer("verify_retries", default=0, minimum=0, maximum=10),
            output_path=f.output_path("output_path"),
            preview_every=f.integer("preview_every", default=0, minimum=0),
        )
    return None  # hello, models, stats, unload, shutdown take no parameters


def _parse_chat_params(f: _Fields, cmd: str) -> object | None:
    """The chat role's `load` and `chat` (PROTOCOL.md: Chat worker). Whether the loaded model can take a request
    (`not_loaded`, `unsupported`, `context_full`) is the server's and the engine's to say."""
    if cmd == "load":
        return ChatLoadParams(model=f.string("model", required=True))
    if cmd == "chat":
        return ChatParams(
            model=f.string("model", required=True),
            messages=f.messages("messages"),
            tools=f.tools("tools"),
            think=f.boolean("think", default=False),
            sampling=f.sampling("sampling"),
            max_tokens=f.integer("max_tokens", required=True, minimum=1, maximum=CHAT_MAX_TOKENS),
            context_limit=f.integer("context_limit", required=True, minimum=CHAT_CONTEXT_MIN, maximum=CHAT_CONTEXT_MAX),
            cache_key=f.string("cache_key", non_empty=True),
        )
    return None  # hello, stats, unload, shutdown take no parameters


def _finite_number(value: Any) -> bool:
    """A JSON number that is a finite float. An integer too large for a float (a 400-digit literal) is not one:
    math.isfinite raises OverflowError on it."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


class _Fields:
    """Typed access to a request's arguments, or (with `args` and `prefix`) to an object inside them, such as
    `sampling`. JSON null counts as absent."""

    def __init__(self, request: Request, args: dict[str, Any] | None = None, prefix: str = ""):
        self._args = request.args if args is None else args
        self._request = request
        self._id = request.id
        self._cmd = request.cmd
        self._prefix = prefix

    def fail(self, name: str, why: str) -> None:
        raise ProtocolError(ErrorCode.BAD_REQUEST, f"{self._cmd}: {self._prefix + name!r} {why}.", self._id)

    def _get(self, name: str, required: bool) -> Any:
        value = self._args.get(name)
        if value is None and required:
            self.fail(name, "is required")
        return value

    def string(self, name: str, *, required: bool = False, non_empty: bool = False) -> Any:
        value = self._get(name, required)
        if value is None:
            return None
        if not isinstance(value, str):
            self.fail(name, "must be a string")
        if non_empty and not value.strip():
            self.fail(name, "must not be empty")
        return value

    def integer(
        self,
        name: str,
        *,
        required: bool = False,
        default: int | None = None,
        minimum: int | None = None,
        maximum: int | None = None,
    ) -> Any:
        value = self._get(name, required)
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, int):
            self.fail(name, "must be an integer")
        self._range(name, value, minimum, maximum)
        return value

    def number(
        self,
        name: str,
        *,
        default: float | None = None,
        minimum: float | None = None,
        maximum: float | None = None,
    ) -> Any:
        value = self._get(name, False)
        if value is None:
            return default
        if not _finite_number(value):
            self.fail(name, "must be a finite number")
        self._range(name, value, minimum, maximum)
        return float(value)

    def boolean(self, name: str, *, default: bool) -> bool:
        value = self._get(name, False)
        if value is None:
            return default
        if not isinstance(value, bool):
            self.fail(name, "must be true or false")
        return value

    def path(self, name: str, *, required: bool = False, must_exist: bool = False) -> Any:
        value = self.string(name, required=required, non_empty=True)
        if value is None:
            return None
        if not os.path.isabs(value):
            self.fail(name, "must be an absolute path")
        if must_exist and not os.path.isfile(value):
            self.fail(name, f"is not an existing file: {value}")
        return value

    def path_list(self, name: str, *, must_exist: bool) -> tuple[str, ...]:
        value = self._get(name, False)
        if value is None:
            return ()
        if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
            self.fail(name, "must be a list of paths")
        for item in value:
            if not os.path.isabs(item):
                self.fail(name, f"must hold absolute paths, got {item!r}")
            if must_exist and not os.path.isfile(item):
                self.fail(name, f"holds a path that is not an existing file: {item}")
        return tuple(value)

    def output_path(self, name: str) -> str:
        value = self.path(name, required=True)
        if Path(value).suffix.lower() not in IMAGE_SUFFIXES:
            self.fail(name, f"must end in one of {sorted(IMAGE_SUFFIXES)}")
        return value

    def checkpoint(self, name: str) -> Any:
        value = self.string(name, non_empty=True)
        if value is None:
            return None
        is_repo = value.count("/") == 1 and not value.startswith(("/", ".", "~"))
        if not (is_repo or os.path.isabs(value)):
            self.fail(name, "must be a Hugging Face repo (org/name) or an absolute path")
        return value

    def loras(self, name: str) -> tuple[LoraSpec, ...]:
        value = self._get(name, False)
        if value is None:
            return ()
        if not isinstance(value, list):
            self.fail(name, 'must be a list of {"path", "scale"} objects')
        loras = []
        for item in value:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                self.fail(name, 'must be a list of {"path", "scale"} objects')
            scale = item.get("scale", 1.0)
            if not _finite_number(scale):
                self.fail(name, "has a scale that is not a finite number")
            loras.append(LoraSpec(path=item["path"], scale=float(scale)))
        return tuple(loras)

    def messages(self, name: str) -> tuple[ChatMessage, ...]:
        value = self._get(name, True)
        if not isinstance(value, list) or not value:
            self.fail(name, "must be a non-empty list of messages")
        return tuple(self._message(f"{name}[{i}]", item) for i, item in enumerate(value))

    def _message(self, where: str, item: Any) -> ChatMessage:
        """One message. A field of another role (`reasoning_content` or `tool_calls` outside an assistant message,
        `tool_call_id` outside a tool message) is refused when it holds something; null, or an empty value of the
        field's own type (`""` for the strings, `[]` for `tool_calls`), is not given. A value of another type is
        refused whatever the role."""
        if not isinstance(item, dict):
            self.fail(where, 'must be an object with "role" and "content"')
        role = item.get("role")
        if role not in MESSAGE_ROLES:
            self.fail(f"{where}.role", f"must be one of {list(MESSAGE_ROLES)}, got {role!r}")
        content = item.get("content")
        if not isinstance(content, str):
            self.fail(f"{where}.content", 'must be a string (send "" when there is none)')
        reasoning = item.get("reasoning_content")
        if reasoning is not None and not isinstance(reasoning, str):
            self.fail(f"{where}.reasoning_content", "must be a string")
        if reasoning and role != "assistant":
            self.fail(f"{where}.reasoning_content", "is only for assistant messages")
        calls = item.get("tool_calls")
        if calls is not None and not isinstance(calls, list):
            self.fail(f"{where}.tool_calls", 'must be a list of {"id", "name", "arguments"} objects')
        if calls and role != "assistant":
            self.fail(f"{where}.tool_calls", "is only for assistant messages")
        call_id = item.get("tool_call_id")
        if call_id is not None and not isinstance(call_id, str):
            self.fail(f"{where}.tool_call_id", "must be a string")
        if role == "tool" and not call_id:
            self.fail(f"{where}.tool_call_id", "is required for tool messages: the id of the call it answers")
        if call_id and role != "tool":
            self.fail(f"{where}.tool_call_id", "is only for tool messages")
        return ChatMessage(
            role=role,
            content=content,
            reasoning_content=reasoning if role == "assistant" else None,
            tool_calls=tuple(self._tool_call(f"{where}.tool_calls[{j}]", c) for j, c in enumerate(calls or ())),
            tool_call_id=call_id if role == "tool" else None,
        )

    def _tool_call(self, where: str, call: Any) -> ToolCall:
        if not isinstance(call, dict):
            self.fail(where, 'must be an object with "id", "name" and "arguments"')
        for key in ("id", "name"):
            if not isinstance(call.get(key), str) or not call[key]:
                self.fail(f"{where}.{key}", "must be a non-empty string")
        if not isinstance(call.get("arguments"), dict):
            self.fail(f"{where}.arguments", "must be a JSON object")
        return ToolCall(id=call["id"], name=call["name"], arguments=call["arguments"])

    def tools(self, name: str) -> tuple[dict[str, Any], ...] | None:
        """OpenAI-style function objects, kept as they are (the template renders their keys). [] counts as null."""
        value = self._get(name, False)
        if value is None:
            return None
        if not isinstance(value, list) or not all(isinstance(tool, dict) for tool in value):
            self.fail(name, "must be a list of function objects")
        return tuple(value) or None

    def sampling(self, name: str) -> SamplingParams | None:
        value = self._get(name, False)
        if value is None:
            return None
        if not isinstance(value, dict):
            self.fail(name, "must be an object or null")
        s = _Fields(self._request, value, prefix=f"{self._prefix}{name}.")
        repetition_penalty = s.number("repetition_penalty")
        if repetition_penalty is not None and repetition_penalty <= 0:
            s.fail("repetition_penalty", "must be above 0 (1 is off)")
        return SamplingParams(
            temperature=s.number("temperature", minimum=0.0),
            top_p=s.number("top_p", minimum=0.0, maximum=1.0),
            top_k=s.integer("top_k", minimum=0),
            min_p=s.number("min_p", minimum=0.0, maximum=1.0),
            presence_penalty=s.number("presence_penalty"),
            repetition_penalty=repetition_penalty,
        )

    def _range(self, name: str, value: float, minimum: float | None, maximum: float | None) -> None:
        if minimum is not None and value < minimum:
            self.fail(name, f"must be at least {minimum}")
        if maximum is not None and value > maximum:
            self.fail(name, f"must be at most {maximum}")
