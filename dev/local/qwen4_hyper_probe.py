"""Compare Qwen4 responses and cache behavior. Use --verify-rows all for parity."""

import argparse
import json
import os
import random
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def archive(request, model, length, *, continuation=False):
    words = "river mountain copper garden maple cloud window silver stone bridge lantern harbor".split()
    rng = random.Random(113)
    data = rng.choices(words, k=length)
    codes = ["VIOLET-372", "FERN-581", "HAZEL-904"]
    size = length - 80
    for _ in range(6):
        if continuation:
            prompt = (
                "The following words are a vocabulary sample.\n"
                + " ".join(data[:size])
                + "\nNow explain in detail how a lighthouse lens works, for a curious visitor."
            )
        else:
            prompt = (
                f"Read the archive. Code A is {codes[0]}. "
                + " ".join(data[: size // 2])
                + f". Code B is {codes[1]}. "
                + " ".join(data[size // 2 : size])
                + f". Code C is {codes[2]}. Return only the codes A, B, C in order as a JSON array."
            )
        body = dict(
            model=model,
            messages=[dict(role="user", content=prompt)],
            reasoning_effort="none",
        )
        count = request("/v1/chat/completions/count_tokens", body)["input_tokens"]
        if count == length:
            return prompt, None if continuation else codes
        size += length - count
    raise ValueError(f"Could not construct a {length}-token prompt")


def lookup_cases():
    def numbered(first, last):
        return "\n".join(
            f'values.append(data["key_{i}"])' for i in range(first, last + 1)
        )

    def copy(text):
        return (
            "Copy the following text exactly, with no introduction or punctuation.\n"
            + text,
            text,
        )

    line = "items.append(value)"
    loop = "\n".join([line] * 24)
    return {
        "warmup": ("Repeat exactly the word orange.", None),
        "code": copy(numbered(0, 13)),
        "loop": copy(loop),
        "limit": (copy(loop)[0], None),
        "series": (
            "Write the next 20 lines following this pattern. Return plain text only, no fences.\n"
            + numbered(1, 5),
            numbered(6, 15),
        ),
        "prose": (
            "Explain in detail how a lighthouse lens works, for a curious visitor.",
            None,
        ),
    }


def cached_pair(
    request, status, body, single, *, second=None, concurrent=True, delayed=None
):
    """Check two cache hits against their respective serial references."""
    cases = [(body, single), second or (body, single)]
    delay_ms = 46 if concurrent and delayed is not None else 0
    before = status()
    if before["active_requests"]:
        raise RuntimeError("Another request is active")

    def send(payload):
        if delay_ms and payload is delayed:
            time.sleep(delay_ms / 1000)
        return request("/v1/chat/completions", payload)

    start = time.monotonic()
    if concurrent:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(send, payload) for payload, _ in cases]
            replies = [future.result() for future in futures]
    else:
        replies = [request("/v1/chat/completions", payload) for payload, _ in cases]
    seconds = time.monotonic() - start
    after = status()
    counts = [
        s["scheduler"]["decode_batches_by_width"].get("b2", 0) for s in (before, after)
    ]
    paired = counts[1] - counts[0]
    failures = []
    if after["requests"]["submitted"] - before["requests"]["submitted"] != 2:
        failures.append("expected exactly two submitted requests")
    if concurrent and paired <= 0:
        failures.append("no overlapping decode")
    if not concurrent and paired:
        failures.append("unexpected overlapping decode in serial control")
    if (
        not after["metal"]["healthy"]
        or after["transport"]["restarts"] != before["transport"]["restarts"]
    ):
        failures.append("unhealthy engine or restart")
    for index, reply in enumerate(replies):
        ref = cases[index][1]
        for key in ("cache_n", "prompt_n", "predicted_n"):
            if reply["timings"][key] != ref["timings"][key]:
                failures.append(f"request {index} {key} differs from serial hit")
        if reply["metrics"].get("speculation") != ref["metrics"].get("speculation"):
            failures.append(f"request {index} speculation differs from serial hit")
        if reply["choices"][0] != ref["choice"]:
            texts = [
                c["message"]["content"] for c in (ref["choice"], reply["choices"][0])
            ]
            failures.append(
                f"request {index} differs after {len(os.path.commonprefix(texts))} characters"
            )
    return {
        "paired_decode_batches": paired,
        "camera_delay_ms": delay_ms,
        "seconds": seconds,
        "replies": replies,
        "failures": failures,
    }


def camera_prompt(body):
    prompt = body["messages"][0]["content"].replace(
        "a lighthouse lens", "a camera lens"
    )
    return dict(body, messages=[dict(role="user", content=prompt)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument(
        "--lookup", action="store_true", help="Use greedy code and prose cases"
    )
    suite.add_argument(
        "--qsa", action="store_true", help="Probe sparse prefill up to 16384 tokens"
    )
    suite.add_argument(
        "--qsa-decode",
        action="store_true",
        help="Test retrieval and longer sparse decoding",
    )
    suite.add_argument(
        "--qsa-cache-repeats",
        type=int,
        metavar="N",
        help="Compare one cold request with N prefix cache hits",
    )
    parser.add_argument(
        "--qsa-prompt-tokens",
        type=int,
        metavar="N",
        help="Set the prompt length for repeated runs (default 24576)",
    )
    parser.add_argument(
        "--qsa-cache-restart",
        action="store_true",
        help="Reuse the reference run's salt and compare disk recovery with its first serial cache hit",
    )
    parser.add_argument(
        "--qsa-cache-pairs",
        type=int,
        metavar="N",
        help="After --qsa-cache-repeats, compare N simultaneous pairs with the first serial hit",
    )
    parser.add_argument(
        "--qsa-cache-mixed",
        action="store_true",
        help="Alternate serial and parallel questions on one prefix, delaying the camera request in half the pairs",
    )
    suite.add_argument(
        "--qsa-cold-repeats",
        type=int,
        metavar="N",
        help="Repeat the cold case N more times with fresh cache salts",
    )
    suite.add_argument(
        "--expert-repeats",
        type=int,
        metavar="N",
        help="Run each expert case once to warm its routes, then N more times",
    )
    args = parser.parse_args()
    if args.qsa_cache_restart:
        if not args.qsa_cache_repeats or not args.reference:
            parser.error(
                "--qsa-cache-restart requires --qsa-cache-repeats and --reference"
            )
        if args.reference.resolve() == args.output.resolve():
            parser.error("Use a separate output file for the restart")
    if args.qsa_cache_pairs is not None and not args.qsa_cache_repeats:
        parser.error("--qsa-cache-pairs requires --qsa-cache-repeats")
    if args.qsa_cache_mixed and not args.qsa_cache_pairs:
        parser.error("--qsa-cache-mixed requires --qsa-cache-pairs")
    for flag in (
        "expert_repeats",
        "qsa_cache_repeats",
        "qsa_cold_repeats",
        "qsa_cache_pairs",
    ):
        value = getattr(args, flag)
        if value is not None and value < 1:
            parser.error(f"--{flag.replace('_', '-')} must be positive")
    qsa_repeats = args.qsa_cache_repeats or args.qsa_cold_repeats
    if args.qsa_prompt_tokens is not None:
        if not qsa_repeats or args.qsa_prompt_tokens < 80:
            parser.error(
                "--qsa-prompt-tokens requires a repeated QSA case and at least 80 tokens"
            )

    def request(path, body=None):
        data = json.dumps(body).encode() if body else None
        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}{path}",
            data,
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.load(response)

    def status():
        # The server can return a cached snapshot while a refresh is pending.
        # Subtracting its counters would give a spurious zero GPU time.
        deadline = time.monotonic() + 10
        while True:
            snapshot = request("/status")
            if not snapshot["transport"]["status_stale"]:
                return snapshot
            if time.monotonic() >= deadline:
                raise RuntimeError("Native status did not refresh")
            time.sleep(0.1)

    model = request("/v1/models")["data"][0]["id"]
    reference = json.loads(args.reference.read_text()) if args.reference else {}
    results = {}
    failures = []
    shared_salt = None
    if qsa_repeats:
        length = args.qsa_prompt_tokens or 24576
        if args.qsa_cache_restart:
            shared_salt = reference.get("long", {}).get("cache_salt")
            if not shared_salt or "long-1" not in reference:
                parser.error("The reference needs a saved cache salt and a serial hit")
            saved = reference["long-1"]["timings"]["prompt_n"]
            if args.qsa_prompt_tokens is not None and length != saved:
                parser.error("The prompt length differs from the restart reference")
            length = saved
        elif args.qsa_cache_repeats:
            shared_salt = uuid.uuid4().hex
        cases = {"long": archive(request, model, length, continuation=True)}
    elif args.lookup or args.expert_repeats:
        cases = lookup_cases()
    else:
        copy = " ".join(["amber birch cedar dune ember fir grove hazel"] * 6)
        cases = {
            "warmup": ("Repeat exactly the word orange.", None),
            "tail32": archive(request, model, 2080),
            "tail288": archive(request, model, 2336),
            "full": archive(request, model, 4096),
            "copy": (
                "Copy the following text exactly, with no introduction or punctuation.\n"
                + copy,
                copy,
            ),
            "prose": (
                "Explain in detail how a lighthouse lens works, for a curious visitor.",
                None,
            ),
        }
    if args.qsa:
        cases = {name: cases[name] for name in ("warmup", "tail32", "tail288", "full")}
        for length in (8192, 16384):
            cases[f"archive-{length}"] = archive(request, model, length)
    if args.qsa_decode:
        cases = {name: cases[name] for name in ("warmup", "tail32", "full")}
        cases["archive-8192"] = archive(request, model, 8192)
        for length in (4096, 8192, 24576):
            cases[f"continue-{length}"] = archive(
                request, model, length, continuation=True
            )
    if args.expert_repeats:
        cases = {name: cases[name] for name in ("code", "loop", "prose")}
    runs = (
        (case, index)
        for case in cases
        for index in range(1 + (args.expert_repeats or qsa_repeats or 0))
    )
    for case, index in runs:
        name = f"{case}-{index}" if index else case
        prompt, expected = cases[case]
        before = status()
        if before["active_requests"]:
            raise RuntimeError("Another request is active")
        start = time.monotonic()
        body = dict(
            model=model,
            messages=[dict(role="user", content=prompt)],
            temperature=0,
            seed=42,
            cache_salt=shared_salt or uuid.uuid4().hex,
            reasoning_effort="none",
            max_tokens=192 if case in ("copy", "loop", "code") else 96,
        )
        answer = request("/v1/chat/completions", body)
        seconds = time.monotonic() - start
        after = status()
        timing = answer["timings"]
        choice = answer["choices"][0]
        content = choice["message"]["content"].strip()
        result = results[name] = {
            "seconds": seconds,
            "choice": choice,
            "timings": timing,
            "metrics": answer["metrics"],
            "identity": after["identity"],
            "verify_rows": after["verify_rows"],
            "prefill_plan": {
                key: after[group][key] - before[group][key]
                for group, key in (
                    ("scheduler", "prefill_batches"),
                    ("cache", "capture_cuts"),
                    ("cache", "state_captures"),
                )
            },
            "thermal": after["thermal_state"],
            "pressure": after["memory_pressure"],
            "metal": after["metal"],
            "gpu_ms": {
                phase: after["model_timing"][phase]["total_gpu_ms"]
                - before["model_timing"][phase]["total_gpu_ms"]
                for phase in ("prefill", "decode")
            },
        }
        if shared_salt:
            result["cache_salt"] = shared_salt
            result["cache_delta"] = {
                key: after["cache"][key] - before["cache"][key]
                for key in ("reused_disk_tokens", "deduplicated_kv_tokens")
            }
        if after.get("streamed_experts"):
            start_decode = before["streamed_experts"]["decode"]
            end_decode = after["streamed_experts"]["decode"]
            result["expert_decode"] = {
                key: end_decode[key] - start_decode[key]
                for key in (
                    "loads",
                    "routed",
                    "read",
                    "read_bytes",
                    "read_ahead",
                    "prefetched",
                )
            }
            result["expert_decode"]["host_steps_ms"] = {
                key: end_decode["host_steps"][key]["total"]
                - start_decode["host_steps"][key]["total"]
                for key in ("pickup_ms", "work_ms", "resume_ms")
            }
        args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        if not content or not after["metal"]["healthy"]:
            raise RuntimeError(f"{name} empty or unhealthy")
        if (timing["cache_n"] > 0) != bool(
            shared_salt and (index or args.qsa_cache_restart)
        ):
            raise RuntimeError(
                f"{name} unexpected cache reuse count {timing['cache_n']}"
            )
        if args.qsa_cache_restart and not index:
            if result["cache_delta"]["reused_disk_tokens"] != timing["cache_n"]:
                failures.append(
                    "first request did not restore its entire prefix from disk"
                )
        if after["transport"]["restarts"] != before["transport"]["restarts"]:
            raise RuntimeError("Engine restarted during the request")
        if after["requests"]["submitted"] != before["requests"]["submitted"] + 1:
            raise RuntimeError("Expected a single submission during the request")
        if name == "limit":
            full = results["loop"]["choice"]["message"]["content"]
            if (
                choice["finish_reason"] != "length"
                or timing["predicted_n"] != 96
                or not full.startswith(choice["message"]["content"])
            ):
                failures.append("length-limited loop differs from full prefix")
        if isinstance(expected, list):
            # Accept a Markdown fence for the retrieval check only. Compare
            # the complete original reply, including any fence, across builds.
            if content.startswith("```json") and content.endswith("```"):
                content = content[7:-3]
            try:
                correct = json.loads(content) == expected
            except json.JSONDecodeError:
                correct = False
            if not correct:
                failures.append(f"{name} retrieval failed")
        elif expected and content != expected:
            failures.append(f"{name} text differs from prompt")
        comparisons = []
        if args.qsa_cache_restart:
            comparisons.append(("pre-restart cache hit", reference["long-1"]))
        elif reference:
            comparisons.append(("reference", reference[name]))
        if index and (
            qsa_repeats or (not reference and result["verify_rows"] == "all")
        ):
            comparisons.append(("first request", results[case]))
        if shared_salt and index > 1:
            # A repeatable restore can still disagree with the cold run.
            comparisons.append(("first cache hit", results[f"{case}-1"]))
        for label, ref in comparisons:
            if choice != ref["choice"]:
                texts = [c["message"]["content"] for c in (choice, ref["choice"])]
                shared = len(os.path.commonprefix(texts))
                failures.append(
                    f"{name} choice mismatch vs {label} ({shared} common characters)"
                )
            if result["identity"]["kv"] != ref["identity"]["kv"]:
                failures.append(f"{name} KV format mismatch vs {label}")
            if result["verify_rows"] != ref["verify_rows"]:
                failures.append(f"{name} verification policy mismatch")
            if (
                label != "first request"
                and timing["cache_n"] != ref["timings"]["cache_n"]
            ):
                failures.append(f"{name} cache reuse count mismatch vs {label}")
            for key in ("prompt_n", "predicted_n"):
                if timing.get(key) != ref["timings"].get(key):
                    failures.append(f"{name} {key} mismatch")
            if result["metrics"].get("speculation") != ref["metrics"].get(
                "speculation"
            ):
                failures.append(f"{name} speculation mismatch vs {label}")
        print(name, timing, result["prefill_plan"], flush=True)
    second = None
    if args.qsa_cache_mixed:
        payload = camera_prompt(body)
        before = status()
        if before["active_requests"]:
            raise RuntimeError("Another request is active")
        start = time.monotonic()
        reply = request("/v1/chat/completions", payload)
        camera = results["camera"] = {
            "seconds": time.monotonic() - start,
            "choice": reply["choices"][0],
            "metrics": reply["metrics"],
            "timings": reply["timings"],
        }
        after = status()
        if (
            not after["metal"]["healthy"]
            or after["transport"]["restarts"] != before["transport"]["restarts"]
            or after["requests"]["submitted"] - before["requests"]["submitted"] != 1
        ):
            failures.append("camera reference was not an isolated healthy request")
        if camera["timings"]["cache_n"] != results["long-1"]["timings"]["cache_n"]:
            failures.append("camera prompt did not reuse the same prefix")
        if camera["choice"] == results["long-1"]["choice"]:
            failures.append("expected distinct answers for the two questions")
        second = (payload, camera)
    for index in range(args.qsa_cache_pairs or 0):
        first, other = (body, results["long-1"]), second
        order = ["long", "camera" if second else "long"]
        modes = [True]
        if second:
            if index % 4 in (1, 2):
                first, other = other, first
                order.reverse()
            modes = [True, False] if index % 2 else [False, True]
        for concurrent in modes:
            name = f"{'pair' if concurrent else 'serial'}-{index + 1}"
            # A different overlap can put the two 64-token draft windows
            # on opposite sides of the vocabulary cutoff.
            delayed = second[0] if second and concurrent and index % 4 >= 2 else None
            pair = results[name] = cached_pair(
                request,
                status,
                *first,
                second=other,
                concurrent=concurrent,
                delayed=delayed,
            )
            pair["order"] = order
            args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False))
            print(
                name,
                pair["seconds"],
                pair["paired_decode_batches"],
                pair["failures"],
                flush=True,
            )
            failures.extend(f"{name} {message}" for message in pair["failures"])
    if failures:
        raise ValueError(", ".join(failures))


if __name__ == "__main__":
    main()
