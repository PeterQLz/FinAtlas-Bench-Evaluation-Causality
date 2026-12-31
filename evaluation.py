#!/usr/bin/env python3
"""Score Cause–Mechanism–Effect triples with a local Qwen3.5-4B judge."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import re
import sys
import time
from collections import Counter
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


ROOT = Path(__file__).resolve().parent
DATA_SHA = "6e7781a8098c9e1a6e670cb9f917753d391ada73131e2369a678b8f19f998928"
PROTOCOL = "causal-CME-v2"
PROMPT = ROOT / "prompts/causality-judge.md"
if not PROMPT.exists():
    PROMPT = ROOT / "judge_prompt.md"


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                v = strict_json(line)
            except ValueError as e:
                raise ValueError(f"{path}, line {n}: {e}") from e
            if not isinstance(v, dict):
                raise ValueError(f"{path}, line {n}: expected object")
            yield v


def valid_step(x):
    return (
        isinstance(x, dict)
        and set(x) == {"cause", "mechanism", "effect"}
        and all(isinstance(v, str) and v.strip() for v in x.values())
    )


def unique_steps(steps):
    seen = set()
    out = []
    for x in steps:
        key = tuple(x[k] for k in ["cause", "mechanism", "effect"])
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out


def parse_steps(record):
    if record.get("at_generation_limit") or record.get("status") == "isolated_truncation":
        raise ValueError("isolated output truncation")
    answer = next(
        (
            record[k]
            for k in ["repaired_answer", "syntax_normalized_answer", "answer", "original_answer"]
            if isinstance(record.get(k), str)
        ),
        None,
    )
    if answer is None:
        raise ValueError("no answer string")
    data = strict_json(answer)
    if (
        not isinstance(data, dict)
        or set(data) != {"causal_chains"}
        or not isinstance(data["causal_chains"], list)
    ):
        raise ValueError("invalid causal_chains object")
    chains = data["causal_chains"]
    if not chains:
        return [], "empty"
    if all(valid_step(x) for x in chains):
        return chains, "flat_ungrouped"
    if not all(isinstance(c, list) and c and all(valid_step(x) for x in c) for c in chains):
        raise ValueError("mixed or invalid causal structure")
    return [x for c in chains for x in c], "explicit_chains"


def load_inputs(paths, overrides, rows, sha, target=None):
    records = {}
    replaced = []
    for override, files in [(False, paths), (True, overrides)]:
        for path in files:
            seen = set()
            # Older inference.py files identify the requested model in run.json only.
            manifest = path.with_name("run.json")
            legacy_model = None
            for r in read_jsonl(path):
                i = r.get("row")
                model = r.get("model")
                if model is None and manifest.is_file():
                    if legacy_model is None:
                        run = strict_json(manifest.read_text(encoding="utf-8"))
                        config = run["config"]
                        if config["data_sha256"] != sha or fingerprint(config) != run["signature"]:
                            raise ValueError(f"Invalid inference manifest: {manifest}")
                        legacy_model = config["model"]["model"]
                    model = legacy_model
                if (
                    type(i) is not int
                    or not 0 <= i < len(rows)
                    or not isinstance(model, str)
                    or not model
                ):
                    raise ValueError(f"{path}: invalid row/model")
                if target and model not in target:
                    continue
                key = (model, i)
                if key in seen:
                    raise ValueError(f"Duplicate model/row inside {path}: {key}")
                seen.add(key)
                if r.get("input_hash") is not None:
                    expected = fingerprint(
                        {"text": rows[i]["Text"], "timestamp": rows[i]["Timestamp"]}
                    )
                    if r["input_hash"] != expected:
                        raise ValueError(f"Input hash mismatch: {key}")
                suffix = f"{sha[:16]}:{i}"
                if "id" in r and (
                    not isinstance(r["id"], str)
                    or not (r["id"] == suffix or r["id"].endswith(":" + suffix))
                ):
                    raise ValueError(f"Dataset identity mismatch: {r['id']}")
                if key in records and not override:
                    raise ValueError(
                        f"Duplicate sample across base inputs: {key}. Use --overrides explicitly."
                    )
                if key in records:
                    replaced.append({"model": model, "row": i, "file": str(path)})
                records[key] = r
    return records, replaced


def prepare(args):
    import pyarrow.parquet as pq

    sha = digest(args.data)
    if sha != args.expected_data_sha256:
        raise ValueError("Dataset hash differs from frozen benchmark")
    rows = pq.read_table(args.data).to_pylist()
    if not rows:
        raise ValueError("Empty dataset")
    for row in rows:
        if not isinstance(row.get("Text"), str) or not isinstance(row.get("Timestamp"), str):
            raise ValueError("Missing Text/Timestamp")
    text = args.judge_prompt.read_text(encoding="utf-8")
    blocks = re.findall(r"```text\n(.*?)\n```", text, re.S)
    if len(blocks) < 2:
        raise ValueError("Prompt requires system and user text blocks")
    system, template = blocks[:2]
    required = ["reference_ids", "prediction_ids", "references", "predictions"]
    if not all("{" + s + "}" in template for s in required):
        raise ValueError("Missing prompt placeholders")
    exemption_block = re.search(r"```json\n(.*?)\n```", text, re.S)
    if not exemption_block:
        raise ValueError("Missing mechanism exemption list in judge prompt")
    exempt = set(strict_json(exemption_block[1]))
    records, replaced = load_inputs(args.predictions, args.overrides, rows, sha, args.target_model)
    models = sorted(set(args.target_model or []) | {k[0] for k in records})
    if not models:
        raise ValueError("No target models")
    samples = []
    jobs = {}
    pending = []
    for model in models:
        for i, row in enumerate(rows):
            rec = records.get((model, i))
            key = f"{model}:{sha[:16]}:{i}"
            raw = row["Causal_Paths"]
            raw = strict_json(raw) if isinstance(raw, str) else raw
            if not isinstance(raw, list):
                raise ValueError(f"Invalid references at row {i}")
            refs = []
            for x in raw:
                if not all(
                    isinstance(x.get(k), str) and x[k].strip()
                    for k in ["Cause", "Mechanism", "Effect"]
                ):
                    raise ValueError(f"Invalid gold step at {i}")
                mechanism = " ".join(x["Mechanism"].lower().split()).strip(" .,;:")
                refs.append(
                    {
                        "cause": x["Cause"],
                        "mechanism": x["Mechanism"],
                        "effect": x["Effect"],
                        "mechanism_required": mechanism not in exempt,
                    }
                )
            reason = None
            pred = []
            shape = None
            if rec is None:
                reason = "missing inference"
            else:
                try:
                    pred, shape = parse_steps(rec)
                except ValueError as e:
                    reason = str(e)
            raw_counts = {"reference_steps": len(refs), "prediction_steps": len(pred)}
            refs = unique_steps(refs)
            pred = unique_steps(pred)
            sample = {
                "id": key,
                "model": model,
                "row": i,
                "references": refs,
                "predictions": pred,
                "shape": shape,
                "blocked": reason,
                "jobs": [],
                "raw_counts": raw_counts,
            }
            if reason:
                pending.append({"id": key, "model": model, "row": i, "reason": reason})
            else:
                for g, ref in enumerate(refs):
                    for start in range(0, len(pred), args.batch_size):
                        indices = list(range(start, min(start + args.batch_size, len(pred))))
                        binding = {
                            "sample_id": key,
                            "g": g,
                            "p": indices,
                            "reference": ref,
                            "predictions": [pred[p] for p in indices],
                        }
                        jid = fingerprint(binding)
                        jobs[jid] = {"id": jid, **binding}
                        sample["jobs"].append(jid)
            samples.append(sample)
    return {
        "sha": sha,
        "rows": len(rows),
        "models": models,
        "samples": samples,
        "jobs": jobs,
        "pending_inputs": pending,
        "system": system,
        "template": template,
        "exempt": sorted(exempt),
        "replaced": replaced,
    }


def messages(job, system, template):
    # Local IDs start from one in every batch, including split batches.
    values = {
        "reference_ids": ["G1"],
        "prediction_ids": [f"P{i + 1}" for i in range(len(job["p"]))],
        "references": [{"id": "G1", **job["reference"]}],
        "predictions": [{"id": f"P{i + 1}", **v} for i, v in enumerate(job["predictions"])],
    }
    template = re.sub(
        r"\{(reference_ids|prediction_ids|references|predictions)\}",
        lambda m: json.dumps(values[m[1]], ensure_ascii=False),
        template,
    )
    return system, template


def parse_judgment(answer, job):
    s = answer.strip()
    if s.startswith("```") and s.endswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s).strip()
    d = strict_json(s)
    n = len(job["p"])
    normalization = []
    if n == 1 and isinstance(d, dict) and set(d) == {"matrix"}:
        d = {**d, "reference_ids": ["G1"], "prediction_ids": ["P1"]}
        normalization = ["restored unique single-pair IDs"]
    if not isinstance(d, dict) or set(d) != {"reference_ids", "prediction_ids", "matrix"}:
        raise ValueError("Invalid judge fields")
    if d["reference_ids"] != ["G1"] or d["prediction_ids"] != [f"P{i + 1}" for i in range(n)]:
        raise ValueError("Unknown, missing or reordered IDs")
    if (
        not isinstance(d["matrix"], list)
        or len(d["matrix"]) != 1
        or not isinstance(d["matrix"][0], list)
        or len(d["matrix"][0]) != n
    ):
        raise ValueError("Missing judgment cells")
    pattern = "[01][01][01]" if job["reference"]["mechanism_required"] else "[01]N[01]"
    if not all(isinstance(c, str) and re.fullmatch(pattern, c) for c in d["matrix"][0]):
        raise ValueError("Invalid component codes or mechanism exemption")
    return d["matrix"][0], normalization


def maximum_matching(edges, gold_count, prediction_count):
    adjacency = {g: sorted(p for gg, p in edges if gg == g) for g in range(gold_count)}

    def size(gs, available):
        owners = {}

        def augment(g, seen):
            for p in adjacency[g]:
                if p not in available or p in seen:
                    continue
                seen.add(p)
                if p not in owners or augment(owners[p], seen):
                    owners[p] = g
                    return True
            return False

        return sum(augment(g, set()) for g in gs)

    available = set(range(prediction_count))
    needed = size(range(gold_count), available)
    selected = []
    for g in range(gold_count):
        for p in adjacency[g]:
            if (
                needed
                and p in available
                and size(range(g + 1, gold_count), available - {p}) == needed - 1
            ):
                selected.append((g, p))
                available.remove(p)
                needed -= 1
                break
    return selected


def cme_metrics(records):
    """Micro-aggregate matched, extra and missed triples before taking ratios."""
    tp, fp, fn = (sum(r["CME"][key] for r in records) for key in ("tp", "fp", "fn"))
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


class Runner:
    def __init__(self, args, plan, signature, cache, generator_factory):
        self.args, self.plan, self.signature, self.cache = args, plan, signature, cache
        self.factory = generator_factory
        self.generator = None

    def store(self, job, codes, **extra):
        r = {
            "id": job["id"],
            "binding": {k: v for k, v in job.items() if k != "id"},
            "codes": codes,
            "run_signature": self.signature,
            **extra,
        }
        append_jsonl(self.args.output_dir / "judgments.jsonl", r)
        self.cache[r["id"]] = r
        return codes

    def judge(self, job):
        if job["id"] in self.cache:
            r = self.cache[job["id"]]
            if (
                r["run_signature"] != self.signature
                or fingerprint(r["binding"]) != job["id"]
                or r["binding"] != {k: v for k, v in job.items() if k != "id"}
            ):
                raise ValueError("Corrupt or mismatched judge cache")
            # Validate cached labels as strictly as newly generated labels.
            fake = {
                "reference_ids": ["G1"],
                "prediction_ids": [f"P{i + 1}" for i in range(len(job["p"]))],
                "matrix": [r["codes"]],
            }
            parse_judgment(json.dumps(fake), job)
            return r["codes"]
        if self.args.score_only:
            return None
        if self.generator is None:
            self.generator = self.factory()
        error = ""
        for attempt in range(self.args.judge_retries + 1):
            response = self.generator.generate(
                *messages(job, self.plan["system"], self.plan["template"]),
                sample_seed=self.args.seed,
            )
            try:
                if response["at_generation_limit"]:
                    raise ValueError("Judge output budget exhausted")
                codes, notes = parse_judgment(response["answer"], job)
                return self.store(job, codes, response=response, normalization=notes)
            except (ValueError, TypeError) as e:
                error = str(e)
                append_jsonl(
                    self.args.output_dir / "judge_attempts.jsonl",
                    {
                        "id": str(time.time_ns()),
                        "job_id": job["id"],
                        "binding": {k: v for k, v in job.items() if k != "id"},
                        "error": error,
                        "response": response,
                        "attempt": attempt + 1,
                    },
                )
        if len(job["p"]) > 1:
            mid = len(job["p"]) // 2
            codes = []
            children = []
            for a, b in [(0, mid), (mid, len(job["p"]))]:
                child = {k: v for k, v in job.items() if k != "id"}
                child["p"] = job["p"][a:b]
                child["predictions"] = job["predictions"][a:b]
                child = {"id": fingerprint(child), **child}
                children.append(child["id"])
                cc = self.judge(child)
                if cc is None:
                    return None
                codes.extend(cc)
            return self.store(job, codes, derived_from_children=children)
        return None


def score_samples(plan, runner):
    scored = []
    pending = list(plan["pending_inputs"])
    done_jobs = 0
    for s in plan["samples"]:
        if s["blocked"]:
            continue
        cells = {}
        missing = []
        for jid in s["jobs"]:
            job = plan["jobs"][jid]
            codes = runner.judge(job)
            if codes is None:
                missing.append(jid)
                continue
            done_jobs += 1
            for p, c in zip(job["p"], codes):
                cells[(job["g"], p)] = c
        if missing:
            pending.append(
                {
                    "id": s["id"],
                    "model": s["model"],
                    "row": s["row"],
                    "reason": "pending judge batches",
                    "job_ids": missing,
                }
            )
            continue
        m, n = len(s["references"]), len(s["predictions"])
        if len(cells) != m * n:
            raise ValueError("Incomplete pair coverage")
        r = {
            "id": s["id"],
            "model": s["model"],
            "row": s["row"],
            "reference_steps": m,
            "prediction_steps": n,
            "shape": s["shape"],
            "raw_counts": s["raw_counts"],
        }
        # N is valid only for an exempt reference, enforced in parse_judgment.
        edges = {pair for pair, code in cells.items() if code in ("111", "1N1")}
        matches = maximum_matching(edges, m, n)
        r["CME"] = {
            "tp": len(matches),
            "fp": n - len(matches),
            "fn": m - len(matches),
            "matches": [{"reference_index": g, "prediction_index": p} for g, p in matches],
        }
        scored.append(r)
        if len(scored) % 10 == 0:
            print(
                json.dumps(
                    {
                        "scored_samples": len(scored),
                        "judge_batches_completed": done_jobs,
                        "pending_samples_so_far": len(pending),
                    }
                ),
                flush=True,
            )
    return scored, pending


def write_results(args, plan, scored, pending):
    def lines(path, records):
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records), encoding="utf-8"
        )
        temp.replace(path)

    lines(args.output_dir / "per_sample.jsonl", scored)
    lines(args.output_dir / "pending_samples.jsonl", pending)
    report = {
        "protocol": PROTOCOL,
        "complete": not pending,
        "dataset_rows_per_model": plan["rows"],
        "models": {},
    }
    for model in plan["models"]:
        rr = [r for r in scored if r["model"] == model]
        pp = [r for r in pending if r["model"] == model]
        report["models"][model] = {
            "complete": not pp,
            "scored_samples": len(rr),
            "pending_samples": len(pp),
            "expected_samples": plan["rows"],
            "grouping_unknown_samples_scored": sum(r["shape"] == "flat_ungrouped" for r in rr),
            "CME": cme_metrics(rr),
        }
        # Each target can finish independently of the other target's inference.
        sub = args.output_dir / fingerprint(model)[:12]
        sub.mkdir(exist_ok=True)
        atomic_json(
            sub / "metrics.json" if not pp else sub / "partial_metrics.json",
            {"model": model, **report["models"][model]},
        )
        if pp and (sub / "metrics.json").exists():
            (sub / "metrics.json").replace(sub / f"metrics.superseded-{time.time_ns()}.json")
    name = "metrics.json" if not pending else "partial_metrics.json"
    atomic_json(args.output_dir / name, report)
    if pending and (args.output_dir / "metrics.json").exists():
        (args.output_dir / "metrics.json").replace(
            args.output_dir / f"metrics.superseded-{time.time_ns()}.json"
        )
    return report


def main(argv=None, generator_factory=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data",
        type=Path,
        help="Benchmark Parquet file. Defaults to the bundled file or inference cache.",
    )
    p.add_argument("--expected-data-sha256", default=DATA_SHA)
    p.add_argument(
        "--predictions", type=Path, nargs="+", default=[ROOT / "inputs/all_records.jsonl"]
    )
    p.add_argument("--overrides", type=Path, nargs="*", default=[])
    p.add_argument(
        "--target-model", action="append", help="Optional exact target model name, repeatable"
    )
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    p.add_argument("--judge-prompt", type=Path, default=PROMPT)
    p.add_argument(
        "--batch-size", type=int, default=4, help="One reference vs at most this many predictions"
    )
    p.add_argument(
        "--judge-retries",
        type=int,
        default=0,
        help="Additional same-size attempts before automatic split",
    )
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--score-only", action="store_true")
    p.add_argument(
        "--resume", action="store_true", help="Compatibility flag; valid cache is always reused"
    )
    add_model_args(p, model_flag="--judge-model", output_tokens=2048)
    args = p.parse_args(argv)
    validate_model_args(args)
    if args.data is None:
        args.data = ROOT / "FinAtlas_Bench.parquet"
        if not args.data.exists():
            from inference import get_data

            args.data = get_data(None, offline=True)
    if not 1 <= args.batch_size <= 16 or args.judge_retries < 0:
        raise ValueError("Invalid batch size or retry count")
    if args.prepare_only and args.score_only:
        raise ValueError("Choose only one of prepare-only or score-only")
    plan = prepare(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    preparation = {
        "available_inputs": len(plan["samples"])
        - sum(r["reason"] == "missing inference" for r in plan["pending_inputs"]),
        "expected_samples": len(plan["samples"]),
        "ready_samples": sum(not s["blocked"] for s in plan["samples"]),
        "pending_inputs": len(plan["pending_inputs"]),
        "pending_reasons": dict(Counter(r["reason"] for r in plan["pending_inputs"])),
        "grouping_unknown_ready_samples": sum(
            s["shape"] == "flat_ungrouped" for s in plan["samples"]
        ),
        "root_judge_batches": len(plan["jobs"]),
        "pair_count": sum(len(j["p"]) for j in plan["jobs"].values()),
        "judge_model_loaded": False,
        "overrides_applied": plan["replaced"],
    }
    atomic_json(args.output_dir / "preparation.json", preparation)
    if args.prepare_only:
        print(json.dumps(preparation, ensure_ascii=False, indent=2))
        return preparation
    common = {
        "protocol": PROTOCOL,
        "data_sha256": plan["sha"],
        "system": plan["system"],
        "template": plan["template"],
        "mechanism_exemption": plan["exempt"],
        "batch_size": args.batch_size,
        "models": model_settings(args),
        "judge_retries": args.judge_retries,
        "scoring": "CME micro precision, recall and F1 with maximum one-to-one triple matching",
    }
    rp = args.output_dir / "run.json"
    spec = None
    if rp.exists():
        run = strict_json(rp.read_text(encoding="utf-8"))
        if run["signature"] != fingerprint(run["config"]) or run["config"]["common"] != common:
            raise ValueError("Judge/data/prompt settings changed; use another output directory")
        if not args.score_only and generator_factory is None:
            spec = resolve_model(args)
            if spec != run["config"]["model_files"]:
                raise ValueError("Judge model files changed")
    else:
        if args.score_only:
            raise ValueError("score-only needs an existing run")
        spec = resolve_model(args) if generator_factory is None else {"kind": "test_fixture"}
        config = {"common": common, "model_files": spec, "versions": package_versions()}
        run = {"signature": fingerprint(config), "config": config}
        atomic_json(rp, run)
    cache = load_jsonl(args.output_dir / "judgments.jsonl", repair_tail=not args.score_only)
    factory = generator_factory or (lambda: LocalGenerator(args, spec))
    runner = Runner(args, plan, run["signature"], cache, factory)
    scored, pending = score_samples(plan, runner)
    report = write_results(args, plan, scored, pending)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Paused. Completed judgments saved; rerun the same command.", file=sys.stderr)
        sys.exit(130)
    except (ValueError, OSError, RuntimeError, ImportError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
