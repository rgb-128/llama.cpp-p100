#!/usr/bin/env python3
"""
Reproducible quality, reasoning, coding, and long-context needle verification suite
for llama.cpp-p100 (and any OpenAI-compatible /v1/chat/completions server).

Modes:
  eval   : 20 deterministic (temperature=0) problems (10 math + 10 executable Python coding tasks)
           reporting exact pass rate, per-problem status, speed, and output MD5 parity.
  needle : Long-context Needle-in-a-Haystack + throughput verification at arbitrary prompt lengths
           (e.g. 30k, 60k, 120k, 200k tokens) placing a unique passkey at configurable depth.
"""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request


MATH_PROBLEMS = [
    (
        "m01_tickets",
        "A cinema sells adult tickets for $14 and child tickets for $9. On Saturday it sold 37 adult tickets and 24 child tickets. What was the total revenue in dollars? Give the final numeric answer on the last line as: ANSWER: <number>",
        "734",
    ),
    (
        "m02_train",
        "A train travels 180 km at 60 km/h and then 240 km at 80 km/h. What is its average speed for the entire trip in km/h? Give the final numeric answer on the last line as: ANSWER: <number>",
        "70",
    ),
    (
        "m03_sum_odd",
        "What is the sum of all odd integers from 1 to 99 inclusive? Give the final numeric answer on the last line as: ANSWER: <number>",
        "2500",
    ),
    (
        "m04_combo",
        "How many distinct 3-person committees can be chosen from a group of 10 people? Give the final numeric answer on the last line as: ANSWER: <number>",
        "120",
    ),
    (
        "m05_mod",
        "What is the remainder when 2^20 is divided by 7? Give the final numeric answer on the last line as: ANSWER: <number>",
        "4",
    ),
    (
        "m06_work",
        "Pipe A can fill a tank in 6 hours and Pipe B can fill the same tank in 12 hours. If both pipes run together, how many hours does it take to fill the tank? Give the final numeric answer on the last line as: ANSWER: <number>",
        "4",
    ),
    (
        "m07_percent",
        "A jacket originally costs $250. It is discounted by 20%, and then a 10% sales tax is applied to the discounted price. What is the final price in dollars? Give the final numeric answer on the last line as: ANSWER: <number>",
        "220",
    ),
    (
        "m08_geom",
        "A right triangle has legs of length 15 and 36. What is its perimeter? Give the final numeric answer on the last line as: ANSWER: <number>",
        "90",
    ),
    (
        "m09_linear",
        "Solve for x: 7x - 19 = 3x + 25. Give the final numeric answer on the last line as: ANSWER: <number>",
        "11",
    ),
    (
        "m10_gcd_lcm",
        "What is the least common multiple (LCM) of 36 and 48? Give the final numeric answer on the last line as: ANSWER: <number>",
        "144",
    ),
]

CODE_PROBLEMS = [
    (
        "c01_merge_intervals",
        "Write a Python function `merge_intervals(intervals)` that merges all overlapping `[start, end]` intervals and returns a sorted list of merged `[start, end]` lists. Output only valid Python code inside a ```python``` block.",
        textwrap.dedent("""
            assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
            assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
            assert merge_intervals([]) == []
            assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]
        """),
    ),
    (
        "c02_edit_distance",
        "Write a Python function `edit_distance(a: str, b: str) -> int` returning the Levenshtein edit distance (insert, delete, replace each cost 1) between strings `a` and `b`. Output only valid Python code inside a ```python``` block.",
        textwrap.dedent("""
            assert edit_distance("kitten", "sitting") == 3
            assert edit_distance("horse", "ros") == 3
            assert edit_distance("", "abc") == 3
            assert edit_distance("abc", "abc") == 0
        """),
    ),
    (
        "c03_valid_brackets",
        "Write a Python function `is_valid_brackets(s: str) -> bool` that checks if brackets `()[]{}` in string `s` are properly matched and nested (ignore non-bracket characters). Output only valid Python code inside a ```python``` block.",
        textwrap.dedent("""
            assert is_valid_brackets("({[]})") is True
            assert is_valid_brackets("([)]") is False
            assert is_valid_brackets("a(b[c]d){e}") is True
            assert is_valid_brackets("(((") is False
            assert is_valid_brackets("") is True
        """),
    ),
    (
        "c04_lis_length",
        "Write a Python function `lis_length(nums: list[int]) -> int` that returns the length of the strictly longest increasing subsequence of `nums` in O(n log n) or O(n^2) time. Output only valid Python code inside a ```python``` block.",
        textwrap.dedent("""
            assert lis_length([10,9,2,5,3,7,101,18]) == 4
            assert lis_length([0,1,0,3,2,3]) == 4
            assert lis_length([7,7,7,7]) == 1
            assert lis_length([]) == 0
        """),
    ),
    (
        "c05_rotated_search",
        "Write a Python function `search_rotated(nums: list[int], target: int) -> int` that searches for `target` in a strictly increasing array rotated at an unknown pivot and returns its index or -1 if not found. Output only valid Python code inside a ```python``` block.",
        textwrap.dedent("""
            assert search_rotated([4,5,6,7,0,1,2], 0) == 4
            assert search_rotated([4,5,6,7,0,1,2], 3) == -1
            assert search_rotated([1], 1) == 0
            assert search_rotated([3,1], 1) == 1
        """),
    ),
    (
        "c06_topo_sort",
        "Write a Python function `can_finish(num_courses: int, prerequisites: list[list[int]]) -> bool` where `[a, b]` means you must take `b` before `a`; return True iff all courses can be finished (no directed cycle). Output only valid Python code inside a ```python``` block.",
        textwrap.dedent("""
            assert can_finish(2, [[1,0]]) is True
            assert can_finish(2, [[1,0],[0,1]]) is False
            assert can_finish(4, [[1,0],[2,1],[3,2]]) is True
            assert can_finish(4, [[1,0],[2,1],[0,2]]) is False
        """),
    ),
    (
        "c07_lru_cache",
        "Write a Python class `LRUCache(capacity: int)` with `get(key: int) -> int` (returns -1 if missing) and `put(key: int, value: int) -> None` evicting the least recently used key when full. Output only valid Python code inside a ```python``` block.",
        textwrap.dedent("""
            c = LRUCache(2)
            c.put(1, 10); c.put(2, 20)
            assert c.get(1) == 10
            c.put(3, 30)
            assert c.get(2) == -1
            c.put(4, 40)
            assert c.get(1) == -1
            assert c.get(3) == 30
            assert c.get(4) == 40
        """),
    ),
    (
        "c08_spiral_order",
        "Write a Python function `spiral_order(matrix: list[list[int]]) -> list[int]` returning all elements of an m x n matrix in clockwise spiral order. Output only valid Python code inside a ```python``` block.",
        textwrap.dedent("""
            assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]
            assert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]
            assert spiral_order([[42]]) == [42]
            assert spiral_order([]) == []
        """),
    ),
    (
        "c09_rpn_eval",
        "Write a Python function `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with `+`, `-`, `*`, `/` where division truncates toward zero (e.g. `-7 / 2 -> -3`). Output only valid Python code inside a ```python``` block.",
        textwrap.dedent("""
            assert eval_rpn(["2","1","+","3","*"]) == 9
            assert eval_rpn(["4","13","5","/","+"]) == 6
            assert eval_rpn(["10","6","9","3","+","-11","*","/","*","17","+","5","+"]) == 22
            assert eval_rpn(["-7","2","/"]) == -3
        """),
    ),
    (
        "c10_coin_change",
        "Write a Python function `coin_change(coins: list[int], amount: int) -> int` returning the fewest number of coins needed to make up `amount`, or -1 if impossible. Output only valid Python code inside a ```python``` block.",
        textwrap.dedent("""
            assert coin_change([1,2,5], 11) == 3
            assert coin_change([2], 3) == -1
            assert coin_change([1], 0) == 0
            assert coin_change([1,3,4], 6) == 2
        """),
    ),
]


def chat_request(url: str, messages: list, max_tokens: int, temperature: float, timeout: int,
                 extra: dict | None = None, api_key: str = "", model: str = "eval"):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": 42,
    }
    if extra:
        payload.update(extra)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}
    return content, reasoning, timings, usage, elapsed


def extract_math_answer(text: str) -> str | None:
    m = re.findall(r"ANSWER\s*:\s*\$?\s*(-?[0-9]+(?:\.[0-9]+)?)", text, flags=re.IGNORECASE)
    if m:
        val = m[-1].rstrip("0").rstrip(".") if "." in m[-1] else m[-1]
        return val
    nums = re.findall(r"-?[0-9]+(?:\.[0-9]+)?", text)
    if nums:
        val = nums[-1].rstrip("0").rstrip(".") if "." in nums[-1] else nums[-1]
        return val
    return None


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1]
    return text


def run_python_tests(code: str, tests: str) -> tuple[bool, str]:
    script = code + "\n\n" + tests + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=10)
        if p.returncode == 0:
            return True, "OK"
        return False, (p.stderr or p.stdout).strip().splitlines()[-1][:140]
    except Exception as e:
        return False, str(e)[:140]
    finally:
        try:
            import os
            os.unlink(path)
        except OSError:
            pass


def run_eval(args):
    extra = {}
    if args.no_think:
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    if args.reasoning_effort:
        extra["reasoning_effort"] = args.reasoning_effort
    math_pass = 0
    code_pass = 0
    tot_tok = 0
    tot_ms = 0.0
    hashes = {}

    print(f"[eval] url={args.url} max_tokens={args.max_tokens} no_think={args.no_think}")
    for name, prompt, expected in MATH_PROBLEMS:
        content, reasoning, timings, usage, elapsed = chat_request(
            args.url,
            [{"role": "user", "content": prompt}],
            args.max_tokens,
            0.0,
            args.timeout,
            extra,
            args.api_key,
            args.model,
        )
        ans = extract_math_answer(content or reasoning)
        ok = ans == expected
        math_pass += int(ok)
        h = hashlib.md5((reasoning + "||" + content).encode()).hexdigest()[:8]
        hashes[name] = h
        tps = timings.get("predicted_per_second") or (usage.get("completion_tokens", 0) / max(elapsed, 1e-6))
        tot_tok += timings.get("predicted_n") or usage.get("completion_tokens", 0)
        tot_ms += timings.get("predicted_ms") or (elapsed * 1000.0)
        print(f"  [{name:18s}] {'PASS' if ok else 'FAIL'} (got={ans} exp={expected}) | {tps:6.2f} t/s | md5={h}")

    for name, prompt, tests in CODE_PROBLEMS:
        content, reasoning, timings, usage, elapsed = chat_request(
            args.url,
            [{"role": "user", "content": prompt}],
            args.max_tokens,
            0.0,
            args.timeout,
            extra,
            args.api_key,
            args.model,
        )
        code = extract_python_code(content or reasoning)
        ok, detail = run_python_tests(code, tests)
        code_pass += int(ok)
        h = hashlib.md5((reasoning + "||" + content).encode()).hexdigest()[:8]
        hashes[name] = h
        tps = timings.get("predicted_per_second") or (usage.get("completion_tokens", 0) / max(elapsed, 1e-6))
        tot_tok += timings.get("predicted_n") or usage.get("completion_tokens", 0)
        tot_ms += timings.get("predicted_ms") or (elapsed * 1000.0)
        print(f"  [{name:18s}] {'PASS' if ok else 'FAIL'} ({detail}) | {tps:6.2f} t/s | md5={h}")

    agg_tps = tot_tok / max(tot_ms / 1000.0, 1e-6)
    overall_hash = hashlib.md5(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]
    print(
        f"[eval] SUMMARY: total={math_pass + code_pass}/20 "
        f"(math={math_pass}/10, code={code_pass}/10) | agg={agg_tps:.2f} t/s | suite_md5={overall_hash}"
    )
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(
                {
                    "math_pass": math_pass,
                    "code_pass": code_pass,
                    "total_pass": math_pass + code_pass,
                    "agg_tps": agg_tps,
                    "hashes": hashes,
                    "suite_md5": overall_hash,
                },
                f,
                indent=2,
            )


def build_haystack(target_tokens: int, depth: float, needle_key: str) -> str:
    # Deterministic non-repeating telemetry lines (~44 tokens/line on Qwen/Gemma tokenizers)
    approx_lines = max(20, int(target_tokens / 44))
    needle_idx = max(1, min(approx_lines - 2, int(approx_lines * depth)))
    subsystems = ["thermal", "power", "bus", "clock", "memory", "scheduler", "link", "sensor"]
    regions = ["north", "south", "east", "west", "central", "alpha", "beta", "gamma"]
    lines = [
        "Below is a long chronological engineering telemetry archive. Read carefully and answer the final question accurately.",
    ]
    for i in range(approx_lines):
        if i == needle_idx:
            lines.append(
                f"EVENT #{i:06d} [CRITICAL VERIFICATION RECORD]: The unique authorization passkey for project "
                f"ORION-PASCAL is {needle_key}. Record this exact token verbatim."
            )
        else:
            sub = subsystems[(i * 7 + 3) % len(subsystems)]
            reg = regions[(i * 11 + 5) % len(regions)]
            val1 = (i * 131 + 17) % 997
            val2 = (i * 257 + 43) % 883
            crc = hashlib.md5(f"rec-{i}-{sub}-{reg}".encode()).hexdigest()[:8]
            lines.append(
                f"LOG #{i:06d} region={reg} subsys={sub} metric_a={val1}.{val2 % 10} "
                f"metric_b={val2} checksum={crc} status=nominal."
            )
    lines.append(
        "\nQuestion: What is the exact unique authorization passkey for project ORION-PASCAL recorded in the archive above? "
        "Reply with ONLY the passkey."
    )
    return "\n".join(lines)


def run_needle(args):
    extra = {}
    if args.no_think:
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    if args.reasoning_effort:
        extra["reasoning_effort"] = args.reasoning_effort
    depths = [float(x) for x in args.depths.split(",")]
    passed = 0
    for idx, depth in enumerate(depths):
        needle_key = f"ZETA-{4173 + idx * 1117}-PASCAL-{int(args.ctx_tokens // 1000)}K"
        prompt = build_haystack(args.ctx_tokens, depth, needle_key)
        content, reasoning, timings, usage, elapsed = chat_request(
            args.url,
            [{"role": "user", "content": prompt}],
            args.max_tokens,
            0.0,
            args.timeout,
            extra,
            args.api_key,
            args.model,
        )
        combined = (content or "") + "\n" + (reasoning or "")
        ok = needle_key in combined
        has_nan = bool(re.search(r"\b(nan|inf|-inf)\b", content or "", flags=re.IGNORECASE))
        ok = ok and not has_nan
        passed += int(ok)
        pp_n = timings.get("prompt_n") or usage.get("prompt_tokens", 0)
        pp_tps = timings.get("prompt_per_second") or 0.0
        tg_tps = timings.get("predicted_per_second") or 0.0
        dr = timings.get("draft_n", 0)
        ac = timings.get("draft_n_accepted", 0)
        acc_str = f" | acc={ac}/{dr} ({100.0*ac/max(1,dr):.1f}%)" if dr else ""
        ans_preview = (content or reasoning).strip().replace("\n", " ")[:70]
        print(
            f"  [needle depth={depth:.2f}] {'PASS' if ok else 'FAIL'} | prompt_tok={pp_n} | "
            f"pp={pp_tps:6.1f} t/s | tg={tg_tps:6.2f} t/s{acc_str} | wall={elapsed:5.1f}s | out={ans_preview!r}"
        )
    print(f"[needle] SUMMARY: {passed}/{len(depths)} passed at target ~{args.ctx_tokens} tokens")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["eval", "needle"], required=True)
    p.add_argument("--url", default="http://127.0.0.1:18089")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--timeout", type=int, default=2400)
    p.add_argument("--no-think", action="store_true")
    p.add_argument("--json-out", default="")
    p.add_argument("--ctx-tokens", type=int, default=32000)
    p.add_argument("--depths", default="0.15,0.50,0.85")
    p.add_argument("--api-key", default="")
    p.add_argument("--model", default="eval")
    p.add_argument("--reasoning-effort", default="")
    args = p.parse_args()
    if args.mode == "eval":
        run_eval(args)
    else:
        run_needle(args)


if __name__ == "__main__":
    main()
