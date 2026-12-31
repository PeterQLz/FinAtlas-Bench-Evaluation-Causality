"""Local model loading and reproducibility helpers. No API client or API calls."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import time
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)


def strict_json(text: str):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError(f"Duplicate JSON key: {k}")
            result[k] = v
        return result

    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)


def load_jsonl(path: Path, repair_tail: bool = False) -> dict[str, dict]:
    if not path.exists():
        return {}
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    result = {}
    offset = 0
    for i, line in enumerate(lines):
        try:
            value = strict_json(line.decode("utf-8"))
            if not isinstance(value, dict) or not isinstance(value.get("id"), str):
                raise ValueError("Each JSONL record must have a string id")
        except (ValueError, UnicodeError) as exc:
            if repair_tail and i == len(lines) - 1 and not line.endswith(b"\n"):
                backup = path.with_name(path.name + f".interrupted-tail-{time.time_ns()}")
                backup.write_bytes(line)
                with path.open("r+b") as f:
                    f.truncate(offset)
                print(f"Saved interrupted tail to {backup}", flush=True)
                break
            raise ValueError(f"Invalid JSONL at {path}, line {i + 1}: {exc}") from exc
        if value["id"] in result:
            raise ValueError(f"Duplicate ID in {path}: {value['id']}")
        result[value["id"]] = value
        offset += len(line)
    if lines and offset == len(raw) and not raw.endswith(b"\n"):
        with path.open("ab") as f:
            f.write(b"\n")
    return result


def append_jsonl(path: Path, value) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def package_versions() -> dict:
    result = {}
    for name in ("torch", "transformers", "accelerate", "huggingface-hub", "pyarrow", "openai"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def add_model_args(parser, model_flag="--model", output_tokens=1024):
    parser.add_argument(
        model_flag,
        dest="model",
        default=DEFAULT_MODEL,
        help="Hugging Face model ID or local model directory",
    )
    parser.add_argument(
        "--revision", default="main", help="Model commit/tag; resolved commit is recorded"
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, or mps")
    parser.add_argument(
        "--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto"
    )
    parser.add_argument("--model-class", choices=["auto", "causal", "image-text"], default="auto")
    parser.add_argument("--prompt-format", choices=["auto", "chat", "plain"], default="auto")
    parser.add_argument("--attention", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument(
        "--thinking",
        choices=["off", "on"],
        default="off",
        help="Controls enable_thinking for templates that support it",
    )
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=32768,
        help="Reject longer inputs, never silently truncate",
    )
    parser.add_argument("--max-new-tokens", type=int, default=output_tokens)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0 uses greedy decoding; a positive value enables sampling",
    )
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--offline", action="store_true", help="Use cached/local models and data only"
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Opt in only for models requiring custom implementation",
    )


def validate_model_args(args):
    if args.max_input_tokens < 1 or args.max_new_tokens < 1:
        raise ValueError("Token limits must be positive")
    if (
        not math.isfinite(args.temperature)
        or not math.isfinite(args.top_p)
        or args.temperature < 0
        or not 0 < args.top_p <= 1
        or args.top_k < 0
    ):
        raise ValueError("Invalid sampling parameters")
    if not math.isfinite(args.repetition_penalty) or args.repetition_penalty <= 0:
        raise ValueError("repetition-penalty must be positive")


def model_settings(args) -> dict:
    keys = (
        "model",
        "revision",
        "device",
        "dtype",
        "model_class",
        "prompt_format",
        "attention",
        "thinking",
        "max_input_tokens",
        "max_new_tokens",
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "seed",
        "trust_remote_code",
    )
    return {k: getattr(args, k) for k in keys}


def resolve_model(args) -> dict:
    path = Path(args.model).expanduser()
    if path.is_dir():
        path = path.resolve()
        files = sorted(
            p
            for p in path.rglob("*")
            if p.is_file()
            and p.suffix
            in {".json", ".safetensors", ".bin", ".model", ".jinja", ".tiktoken", ".txt", ".py"}
        )
        if not (path / "config.json").exists():
            raise ValueError(f"Local model directory has no config.json: {path}")
        print("Hashing local model files for reproducibility...", flush=True)
        return {
            "path": str(path),
            "kind": "local",
            "content_hash": fingerprint({str(p.relative_to(path)): digest(p) for p in files}),
        }
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            args.model,
            revision=args.revision,
            local_files_only=args.offline,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.bin",
                "*.model",
                "*.txt",
                "*.tiktoken",
                "*.jinja",
                "*.py",
            ],
        )
    ).resolve()
    return {
        "path": str(path),
        "kind": "huggingface",
        "repository": args.model,
        "resolved_revision": path.name,
    }


class LocalGenerator:
    """One model, one document at a time; keeps peak memory predictable."""

    def __init__(self, args, spec: dict):
        import torch
        import transformers
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )

        self.torch, self.args = torch, args
        transformers.set_seed(args.seed)
        device = args.device
        if device == "auto":
            device = (
                "cuda:0"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        if device == "cuda":
            device = "cuda:0"
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError(
                    "CUDA is unavailable. Use --device cpu or install a CUDA PyTorch build."
                )
            torch.cuda.set_device(self.device)
        dtype_name = args.dtype
        if dtype_name == "auto":
            dtype_name = (
                ("bfloat16" if torch.cuda.is_bf16_supported() else "float16")
                if (self.device.type == "cuda")
                else "float32"
            )
        self.dtype_name = dtype_name
        kwargs = dict(local_files_only=True, trust_remote_code=args.trust_remote_code)
        config = AutoConfig.from_pretrained(spec["path"], **kwargs)
        selected = args.model_class
        if selected == "auto":
            selected = (
                "image-text"
                if type(config) in AutoModelForImageTextToText._model_mapping
                else "causal"
            )
        if selected == "image-text":
            model_class = AutoModelForImageTextToText
        else:
            model_class = AutoModelForCausalLM
        # The benchmark is text-only, even when the checkpoint includes vision.
        # Load its official tokenizer/template without image or video processing.
        self.interface = self.tokenizer = AutoTokenizer.from_pretrained(spec["path"], **kwargs)
        template = getattr(self.interface, "chat_template", None) or getattr(
            self.tokenizer, "chat_template", None
        )
        self.use_chat = args.prompt_format != "plain" and bool(template)
        if args.prompt_format == "chat" and not template:
            raise ValueError("This model has no chat template. Select --prompt-format plain.")
        self.model = model_class.from_pretrained(
            spec["path"],
            config=config,
            dtype=getattr(torch, dtype_name),
            device_map={"": str(self.device)},
            attn_implementation=args.attention,
            **kwargs,
        )
        self.model.eval()
        self.model.requires_grad_(False)
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        self.context_limit = getattr(text_config, "max_position_embeddings", None)
        self.runtime = {
            "model_class": type(self.model).__name__,
            "device": str(self.device),
            "dtype": dtype_name,
            "prompt_format": "chat" if self.use_chat else "plain",
        }
        print(json.dumps(self.runtime), flush=True)

    def encode(self, system: str, user: str):
        if self.use_chat:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            try:
                encoded = self.interface.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    enable_thinking=self.args.thinking == "on",
                )
            except Exception as exc:
                raise ValueError(
                    "Chat template could not encode this request. Check the model's template, "
                    "or explicitly select --prompt-format plain."
                ) from exc
        else:
            encoded = self.tokenizer(
                system + "\n\n" + user + "\n\nAnswer:\n",
                return_tensors="pt",
                add_special_tokens=True,
            )
        n = encoded["input_ids"].shape[-1]
        if n > self.args.max_input_tokens:
            raise ValueError(
                f"Input has {n} tokens, above --max-input-tokens={self.args.max_input_tokens}. "
                "No text was truncated. Increase the limit in a new output directory."
            )
        if self.context_limit and n + self.args.max_new_tokens > self.context_limit:
            raise ValueError(
                f"Input plus generation budget exceeds model context {self.context_limit}"
            )
        return encoded

    def generate(self, system: str, user: str, sample_seed: int) -> dict:
        args, torch = self.args, self.torch
        import transformers

        transformers.set_seed(sample_seed)
        encoded = self.encode(system, user)
        encoded = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in encoded.items()}
        n = encoded["input_ids"].shape[-1]
        from transformers import GenerationConfig

        base = self.model.generation_config
        eos = base.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = eos[0] if isinstance(eos, list) else eos
        generation = GenerationConfig(
            do_sample=args.temperature > 0,
            num_beams=1,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
            eos_token_id=eos,
            pad_token_id=pad,
            use_cache=True,
        )
        if args.temperature > 0:
            generation.temperature, generation.top_p, generation.top_k = (
                args.temperature,
                args.top_p,
                args.top_k,
            )
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**encoded, generation_config=generation)
        tokens = output[0, n:]
        answer = self.tokenizer.decode(tokens, skip_special_tokens=True)
        # Retain only the final answer from models with a separate thinking section.
        if "</think>" in answer:
            answer = answer.rsplit("</think>", 1)[1]
        eos_ids = eos if isinstance(eos, list) else [eos]
        stopped = bool(len(tokens) and int(tokens[-1]) in eos_ids)
        return {
            "answer": answer.strip(),
            "input_tokens": n,
            "generated_tokens": len(tokens),
            "at_generation_limit": len(tokens) >= args.max_new_tokens and not stopped,
            "seconds": round(time.perf_counter() - started, 4),
            "runtime": self.runtime,
        }
