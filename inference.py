#!/usr/bin/env python3
"""Extract causal chains through an OpenAI-compatible API; preserve raw answers."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import urllib.request
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parent
DATA_COMMIT = "bc00a1d0ba7ee2c9526a0edd576ce887162f6958"
DATA_SHA256 = "6e7781a8098c9e1a6e670cb9f917753d391ada73131e2369a678b8f19f998928"
DATA_URL = f"https://raw.githubusercontent.com/PeterQLz/FinAtlas/{DATA_COMMIT}/FinAtlas_Bench.parquet"
PROTOCOL = "causality-extraction-v0.2"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode("utf-8")).hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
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


def read_prompt(path: Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    fields = []
    for heading in ("System", "User"):
        match = re.search(rf"^## {heading}\s*\n+\x60\x60\x60text\r?\n(.*?)\x60\x60\x60",
                          text, re.M | re.S)
        if not match:
            raise ValueError(f"Missing ## {heading} text block in {path}")
        fields.append(match.group(1).strip())
    return fields[0], fields[1]


def render(template: str, **values) -> str:
    # Replace only known placeholders, not the literal JSON braces in prompts.
    pattern = "|".join(re.escape("{" + k + "}") for k in values)
    return re.sub(pattern, lambda m: str(values[m.group(0)[1:-1]]), template)


def get_data(path: str | None, offline: bool = False) -> Path:
    if path:
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        return resolved
    resolved = ROOT / ".cache" / f"FinAtlas_Bench-{DATA_COMMIT}.parquet"
    if not resolved.exists():
        if offline:
            raise FileNotFoundError("Dataset is not cached. Supply --data /path/to/file.parquet.")
        resolved.parent.mkdir(parents=True, exist_ok=True)
        tmp = resolved.with_suffix(".download")
        req = urllib.request.Request(DATA_URL, headers={"User-Agent": "FinAtlas-Bench-Evaluation"})
        print("Downloading the pinned public benchmark...", flush=True)
        with urllib.request.urlopen(req, timeout=120) as src, tmp.open("wb") as dst:
            while block := src.read(1024 * 1024):
                dst.write(block)
        if digest(tmp) != DATA_SHA256:
            tmp.unlink()
            raise ValueError("Downloaded dataset checksum does not match the pinned benchmark")
        os.replace(tmp, resolved)
    if digest(resolved) != DATA_SHA256:
        raise ValueError("Cached benchmark checksum mismatch. Use a verified file with --data.")
    return resolved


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


def start_run(directory: Path, config: dict, resume: bool) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "run.json"
    signature = fingerprint(config)
    if manifest_path.exists():
        if not resume:
            raise ValueError(f"{directory} already has a run. Use --resume or a new --output-dir.")
        old = strict_json(manifest_path.read_text(encoding="utf-8"))
        if old["signature"] != signature:
            raise ValueError("Run configuration changed. Use a new --output-dir.")
        return old
    if any(directory.iterdir()):
        raise ValueError(f"Refusing to mix a new run with existing files in {directory}")
    manifest = {"signature": signature, "config": config, "created_unix": time.time()}
    atomic_json(manifest_path, manifest)
    return manifest


def normalize_api_url(value: str) -> str:
    parts = urlsplit(value.strip())
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("--base-url must be an absolute HTTP(S) API base URL")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("--base-url must not contain credentials, a query, or a fragment")
    path = parts.path.rstrip("/")
    if path.endswith("/chat/completions"):
        path = path[:-len("/chat/completions")]
    if not path:
        path = "/v1"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def resolve_api_key(args) -> str:
    if args.api_key is not None:
        key = args.api_key.strip()
    elif args.api_key_file is not None:
        key = args.api_key_file.expanduser().read_text(encoding="utf-8-sig").strip()
    else:
        key = os.environ.get(args.api_key_env, "").strip()
    if not key or "\n" in key or "\r" in key:
        raise ValueError("Provide one API key with --api-key, --api-key-file, or the environment "
                         f"variable selected by --api-key-env (default MINIMAX_API_KEY).")
    return key


class ApiGenerator:
    """OpenAI-compatible Chat Completions. Does not load local model weights."""

    def __init__(self, args, settings: dict):
        from openai import OpenAI
        self.settings = settings
        self._api_key = resolve_api_key(args)
        # Retries are implemented here so the number of requests is explicit.
        self.client = OpenAI(base_url=settings["base_url"], api_key=self._api_key,
                             timeout=settings["timeout"], max_retries=0)

    def generate(self, system: str, user: str, sample_seed=None) -> dict:
        from openai import APIConnectionError, APIStatusError, APITimeoutError
        settings = self.settings
        if settings["max_input_chars"] and len(system) + len(user) > settings["max_input_chars"]:
            raise ValueError("Input exceeds --max-input-chars. No text was truncated.")
        payload = {"model": settings["model"], "stream": False,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": user}],
                   settings["token_limit_field"]: settings["max_completion_tokens"]}
        for name in ("temperature", "top_p", "reasoning_effort"):
            if settings[name] is not None:
                payload[name] = settings[name]
        started = time.perf_counter()
        for attempt in range(settings["api_retries"] + 1):
            try:
                response = self.client.chat.completions.create(**payload)
                break
            except (APIConnectionError, APIStatusError, APITimeoutError) as exc:
                status = getattr(exc, "status_code", None)
                transient = isinstance(exc, APIConnectionError) or status in {408, 409, 429} or (
                    status is not None and status >= 500)
                if not transient or attempt == settings["api_retries"]:
                    detail = str(exc).replace(self._api_key, "[REDACTED]")[:400]
                    raise RuntimeError(f"API request failed ({type(exc).__name__}, HTTP {status}): {detail}") from None
                print(f"Temporary API error (HTTP {status}); retry {attempt+1}/{settings['api_retries']}",
                      file=sys.stderr, flush=True)
                time.sleep(min(2 ** attempt, 15))
        extra = getattr(response, "model_extra", None) or {}
        provider_status = extra.get("base_resp")
        if isinstance(provider_status, dict) and provider_status.get("status_code", 0) != 0:
            message = str(provider_status.get("status_msg", "")).replace(self._api_key, "[REDACTED]")[:300]
            raise RuntimeError(f"Provider error {provider_status['status_code']}: {message}")
        if not response.choices:
            raise RuntimeError("API response contains no choices. No prediction was saved.")
        choice = response.choices[0]
        answer = choice.message.content or ""
        if not isinstance(answer, str):
            raise RuntimeError("Expected a text message.content in the API response")
        # Do not read or save reasoning_content. Only the final answer is evaluated.
        usage = response.usage.model_dump(mode="json") if response.usage is not None else {}
        return {"answer": answer.strip(), "input_tokens": usage.get("prompt_tokens"),
                "generated_tokens": usage.get("completion_tokens"),
                "at_generation_limit": choice.finish_reason == "length",
                "finish_reason": choice.finish_reason, "usage": usage,
                "response_model": response.model, "response_id": response.id,
                "received_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "api_attempts": attempt + 1, "seconds": round(time.perf_counter() - started, 4),
                "runtime": {"backend": "api", "base_url": settings["base_url"]}}


def parse_chains(answer: str) -> list[list[dict]]:
    value = strict_json(answer.strip())
    if not isinstance(value, dict) or set(value) != {"causal_chains"}:
        raise ValueError('Expected exactly {"causal_chains": [...]}')
    chains = value["causal_chains"]
    if not isinstance(chains, list):
        raise ValueError("causal_chains must be a list")
    for chain in chains:
        if not isinstance(chain, list) or not chain:
            raise ValueError("Each chain must be a nonempty list")
        for step in chain:
            if not isinstance(step, dict) or set(step) != {"cause", "mechanism", "effect"}:
                raise ValueError("Each step must contain exactly cause, mechanism and effect")
            if any(not isinstance(v, str) or not v.strip() for v in step.values()):
                raise ValueError("Every causal field must be a nonempty string")
    return chains


def load_rows(path: Path) -> tuple[list[dict], str]:
    import pyarrow.parquet as pq
    file_hash = digest(path)
    parquet = pq.ParquetFile(path)
    missing = {"Text", "Timestamp"} - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"Missing Parquet columns: {sorted(missing)}")
    columns = ["Text", "Timestamp"] + (["Type"] if "Type" in parquet.schema_arrow.names else [])
    rows = []
    for i, raw in enumerate(parquet.read(columns=columns).to_pylist()):
        if not isinstance(raw["Text"], str) or not raw["Text"].strip():
            raise ValueError(f"Empty or invalid Text at row {i}")
        text = raw["Text"]
        timestamp = str(raw["Timestamp"]) if raw["Timestamp"] is not None else ""
        rows.append({"id": f"{file_hash[:16]}:{i}", "row": i, "text": text,
                     "timestamp": timestamp, "source": str(raw.get("Type", "UNKNOWN")),
                     "input_hash": fingerprint({"text": text, "timestamp": timestamp})})
    if not rows:
        raise ValueError("Dataset is empty")
    return rows, file_hash


def api_settings(args) -> dict:
    base_url = normalize_api_url(args.base_url)
    if not args.model.strip():
        raise ValueError("--model must not be empty")
    if args.max_completion_tokens < 1 or args.api_retries < 0:
        raise ValueError("Output budget must be positive; retries must be nonnegative")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.max_input_chars < 0:
        raise ValueError("Invalid timeout or input limit")
    if args.temperature is not None and (not math.isfinite(args.temperature) or not 0 <= args.temperature <= 2):
        raise ValueError("--temperature must be between 0 and 2")
    if args.top_p is not None and (not math.isfinite(args.top_p) or not 0 < args.top_p <= 1):
        raise ValueError("--top-p must be in (0,1]")
    effort = args.reasoning_effort
    if args.model.lower().startswith("minimax-m"):
        effort = effort or "low"
    return {"base_url": base_url, "model": args.model,
            "max_completion_tokens": args.max_completion_tokens,
            "token_limit_field": args.token_limit_field,
            "temperature": args.temperature, "top_p": args.top_p,
            "reasoning_effort": effort, "timeout": args.timeout,
            "api_retries": args.api_retries, "max_input_chars": args.max_input_chars}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--base-url", "--api-base-url", default="https://api.minimax.io/v1")
    parser.add_argument("--model", default="MiniMax-M3.1-Flash")
    keys = parser.add_mutually_exclusive_group()
    keys.add_argument("--api-key")
    keys.add_argument("--api-key-file", type=Path)
    parser.add_argument("--api-key-env", default="MINIMAX_API_KEY")
    parser.add_argument("--max-completion-tokens", "--max-new-tokens", type=int, default=12288,
                        help="Total completion budget, including reasoning where applicable")
    parser.add_argument("--token-limit-field", choices=["max_completion_tokens", "max_tokens"], default="max_completion_tokens")
    parser.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high", "xhigh", "max"],
                        help="Omitted for other models unless set; MiniMax-M defaults to low")
    parser.add_argument("--temperature", type=float, help="Omit to use the service default")
    parser.add_argument("--top-p", type=float, help="Omit to use the service default")
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--api-retries", type=int, default=2, help="Retries only for transient connection/HTTP errors")
    parser.add_argument("--max-input-chars", type=int, default=0, help="0 disables this optional check; inputs are never truncated")
    parser.add_argument("--data", help="Local Parquet; otherwise use the pinned public benchmark")
    parser.add_argument("--offline", action="store_true", help="Require a local/cached dataset; API generation still needs a network")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, help="Use the first N rows")
    selection.add_argument("--rows", help="Comma-separated zero-based row indices, e.g. 0,2,4,10")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Validate without reading a key or calling the API")
    parser.add_argument("--prompt-file", type=Path, default=ROOT / "prompts/causality-extraction.md")
    args = parser.parse_args(argv)
    settings = api_settings(args)
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    all_rows, data_hash = load_rows(get_data(args.data, args.offline))
    if args.rows is not None:
        indices = [int(i.strip()) for i in args.rows.split(",")]
        if not indices or len(indices) != len(set(indices)) or any(i < 0 or i >= len(all_rows) for i in indices):
            raise ValueError("--rows must contain unique valid row indices")
        rows = [all_rows[i] for i in indices]
    else:
        rows = all_rows[:args.limit] if args.limit is not None else all_rows
    system, template = read_prompt(args.prompt_file)
    if "{text}" not in template or "{timestamp}" not in template:
        raise ValueError("Prompt requires {text} and {timestamp}")
    if args.prepare_only:
        print(json.dumps({"selected_rows": [r["row"] for r in rows], "dataset_rows": len(all_rows),
                          "data_sha256": data_hash, "api_called": False, "model_loaded": False}, indent=2))
        return
    versions = {}
    for name in ("openai", "pyarrow"):
        versions[name] = importlib.metadata.version(name)
    config = {"protocol": PROTOCOL, "stage": "inference", "data_sha256": data_hash,
              "selected_rows": [r["row"] for r in rows], "model": settings,
              "prompt": {"system": system, "user": template}, "versions": versions}
    run = start_run(args.output_dir, config, args.resume)
    path = args.output_dir / "predictions.jsonl"
    cached = load_jsonl(path, repair_tail=args.resume)
    expected = {r["id"]: r for r in rows}
    if set(cached) - set(expected):
        raise ValueError("Prediction cache contains unknown sample IDs")
    for key, record in cached.items():
        if record.get("input_hash") != expected[key]["input_hash"]:
            raise ValueError(f"Cached input mismatch: {key}")
    generator = None
    for index, row in enumerate(rows, 1):
        if row["id"] in cached:
            continue
        if generator is None:
            generator = ApiGenerator(args, settings)
        response = generator.generate(system, render(template, text=row["text"], timestamp=row["timestamp"]))
        chains, error = None, None
        if response["at_generation_limit"]:
            error = "API reached its output limit; retained for review"
        else:
            try:
                chains = parse_chains(response["answer"])
            except ValueError as exc:
                error = str(exc)
        record = {"id": row["id"], "row": row["row"], "source": row["source"],
                  "model": settings["model"],
                  "input_hash": row["input_hash"], **response,
                  "causal_chains": chains, "format_error": error}
        append_jsonl(path, record)
        cached[row["id"]] = record
        steps = sum(map(len, chains)) if chains is not None else "REVIEW"
        print(f"[{index}/{len(rows)}] row={row['row']} causal_steps={steps}", flush=True)
    atomic_json(args.output_dir / "summary.json", {
        "inference_complete": True, "samples": len(rows), "dataset_rows": len(all_rows),
        "scope": "full" if len(rows) == len(all_rows) else "subset",
        "valid_structured_answers": sum(r["causal_chains"] is not None for r in cached.values()),
        "needs_review": sum(r["format_error"] is not None for r in cached.values()),
        "generation_limit_count": sum(r["at_generation_limit"] for r in cached.values()),
        "api_attempts": sum(r.get("api_attempts", 0) for r in cached.values()),
        "input_tokens": sum(r.get("input_tokens") or 0 for r in cached.values()),
        "completion_tokens": sum(r.get("generated_tokens") or 0 for r in cached.values()),
        "run_signature": run["signature"], "judge_executed": False})
    print(f"Saved {len(rows)} answers to {path}. Formatting issues remain available for review.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Paused. Completed answers are saved. Rerun with --resume.", file=sys.stderr)
        sys.exit(130)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
