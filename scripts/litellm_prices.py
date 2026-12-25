"""Keep Orqestra's copy of LiteLLM's price list current, and show where it disagrees with models.json.

    python scripts/litellm_prices.py sync       # download, write src/orqestra/llm/data/litellm_prices.json, print the changes
    python scripts/litellm_prices.py compare    # LiteLLM vs Orqestra's models.json, model by model
    python scripts/litellm_prices.py compare --markdown > report.md

``sync`` exits 0 whether or not prices changed; the weekly workflow opens a pull request only when the file changed.
The upstream file is MIT licensed (https://github.com/BerriAI/litellm/blob/main/LICENSE); its licence text is kept
inside the snapshot.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx2

from orqestra.llm.capabilities import get_catalog
from orqestra.llm.litellm_prices import (
    LITELLM_PROVIDERS,
    LITELLM_SOURCE_URL,
    LiteLLMPrices,
    litellm_snapshot_from_upstream,
)
from orqestra.llm.pricing import Price
from orqestra.llm.providers._base.tls import system_trust

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "src" / "orqestra" / "llm" / "data" / "litellm_prices.json"
LICENSE_URL = "https://raw.githubusercontent.com/BerriAI/litellm/main/LICENSE"
COMMITS_URL = "https://api.github.com/repos/BerriAI/litellm/commits?path=model_prices_and_context_window.json&per_page=1"
HEADERS = {"User-Agent": "orqestra-price-sync"}


def _get(client: httpx2.Client, url: str) -> httpx2.Response:
    answer = client.get(url, headers=HEADERS)
    answer.raise_for_status()

    return answer


def _commit(client: httpx2.Client) -> str | None:
    """The upstream commit that last changed the price file (best effort: the API may rate-limit)."""
    try:
        found = _get(client, COMMITS_URL).json()
    except (httpx2.HTTPError, ValueError):
        return None

    return str(found[0]["sha"]) if isinstance(found, list) and found else None


def _mit_text(license_file: str) -> str:
    """The MIT part of LiteLLM's licence file (the enterprise folder, which we do not use, has its own licence)."""
    start = license_file.find("MIT License")

    return license_file[start:].strip() if start >= 0 else license_file.strip()


def _rates(price: Price | None) -> tuple[float, float, float | None, float | None] | None:
    return None if price is None else (price.input, price.output, price.cached_input, price.cache_write)


def _describe(price: Price | None) -> str:
    if price is None:
        return "-"

    text = f"in {price.input:g} / out {price.output:g}"

    if price.cached_input is not None:
        text += f" / cache read {price.cached_input:g}"

    return text


def changes(old: LiteLLMPrices | None, new: LiteLLMPrices) -> list[str]:
    """Added, removed and repriced models between two snapshots."""
    lines: list[str] = []

    for provider in sorted(LITELLM_PROVIDERS):
        before = old.catalog(provider) if old is not None else None
        after = new.catalog(provider)
        old_ids = set(before.ids()) if before is not None else set()
        new_ids = set(after.ids()) if after is not None else set()

        for model in sorted(new_ids - old_ids):
            lines.append(f"+ {provider}:{model}  {_describe(new.price(provider, model))}")

        for model in sorted(old_ids - new_ids):
            lines.append(f"- {provider}:{model}  (no longer priced upstream)")

        for model in sorted(old_ids & new_ids):
            was, now = (old.price(provider, model) if old else None), new.price(provider, model)

            if _rates(was) != _rates(now):
                lines.append(f"~ {provider}:{model}  {_describe(was)}  ->  {_describe(now)}")

    return lines


def sync(_: argparse.Namespace) -> int:
    with httpx2.Client(timeout=120, verify=system_trust(), follow_redirects=True) as client:
        data: Any = _get(client, LITELLM_SOURCE_URL).json()
        license_text = _mit_text(_get(client, LICENSE_URL).text)
        commit = _commit(client)

    if not isinstance(data, Mapping):
        print("The upstream file is not a JSON object; nothing written.", file=sys.stderr)

        return 1

    snapshot = litellm_snapshot_from_upstream(data, commit=commit, license_text=license_text)
    new = LiteLLMPrices(snapshot, origin=LITELLM_SOURCE_URL)
    old = LiteLLMPrices.from_file(SNAPSHOT) if SNAPSHOT.is_file() else None
    found = changes(old, new)

    if old is not None and not found:
        print(f"No price changes (upstream commit {commit}). Snapshot left as it is.")

        return 0

    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {SNAPSHOT.relative_to(ROOT)}: {len(new)} models from {len(new.providers())} providers, upstream commit {commit}.")
    print(f"{len(found)} change(s):" if old is not None else "First snapshot.")

    for line in found[:500]:
        print("  " + line)

    if len(found) > 500:
        print(f"  ... and {len(found) - 500} more")

    return 0


def compare(args: argparse.Namespace) -> int:
    """Models priced by both LiteLLM and models.json, and whether they agree."""
    prices = LiteLLMPrices.from_file(SNAPSHOT)
    agree = differ = only_ours = 0
    rows: list[tuple[str, str, str, str]] = []

    for provider in sorted(LITELLM_PROVIDERS):
        ours = get_catalog(provider)

        if ours is None:
            continue

        for info in ours.models("chat"):
            mine = ours.price(info.id)

            if mine is None:
                continue

            theirs = prices.price(provider, info.id)

            if theirs is None:
                only_ours += 1
                rows.append((provider, info.id, _describe(mine), "not in LiteLLM"))
            elif _rates(theirs)[:2] == _rates(mine)[:2]:  # type: ignore[index]
                agree += 1
            else:
                differ += 1
                rows.append((provider, info.id, _describe(mine), _describe(theirs)))

    header = f"LiteLLM snapshot {prices.fetched_on} (commit {prices.commit}) vs Orqestra models.json"
    summary = f"input and output prices agree: {agree} · differ: {differ} · only in models.json: {only_ours}"

    if args.markdown:
        print(f"# {header}\n\n{summary}\n\n| Model | models.json | LiteLLM |\n|---|---|---|")

        for provider, model, mine_text, theirs_text in rows:
            print(f"| `{provider}:{model}` | {mine_text} | {theirs_text} |")
    else:
        print(header)
        print(summary)

        for provider, model, mine_text, theirs_text in rows:
            print(f"  {provider}:{model}\n      models.json: {mine_text}\n      LiteLLM:     {theirs_text}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sync", help="download LiteLLM's prices and update the snapshot").set_defaults(run=sync)
    report = commands.add_parser("compare", help="compare the snapshot with models.json")
    report.add_argument("--markdown", action="store_true", help="print a Markdown table")
    report.set_defaults(run=compare)
    args = parser.parse_args()

    return int(args.run(args))


if __name__ == "__main__":
    raise SystemExit(main())
