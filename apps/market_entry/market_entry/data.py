"""Market indicators from Our World in Data, kept locally: downloaded once a day, reused offline.

A slow or broken connection is normal, so a failed download falls back to the last saved copy and says so.
"""

from __future__ import annotations

import csv
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx2

import orqestra as oq
from market_entry.catalog import COUNTRIES, INDICATORS, Indicator

GRAPHER = "https://ourworldindata.org/grapher"
USER_AGENT = "market-entry-desk/1.0 (data reader; python-httpx2)"  # generic: nothing about who runs it


class DataError(Exception):
    """No data: unknown indicator, or no connection and no saved copy."""


@dataclass(frozen=True)
class Point:
    code: str
    country: str
    year: int
    value: float


@dataclass
class Series:
    indicator: Indicator
    source: str
    url: str
    points: list[Point] = field(default_factory=list)
    origin: str = "downloaded"  # or "saved copy", or "saved copy (download failed)"

    def to_csv(self) -> str:
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["country", "code", "year", "value"])
        writer.writerows([p.country, p.code, p.year, p.value] for p in self.points)
        return out.getvalue()


class OpenData:
    """Downloads indicator series into ``cache``. ``client``: your own ``httpx2.Client`` (tests pass a fake one)."""

    def __init__(self, cache: Path, *, client: httpx2.Client | None = None, max_age_hours: float = 24.0) -> None:
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.max_age = max_age_hours * 3600
        self._client = client or httpx2.Client(timeout=30.0, verify=oq.tools.system_trust(), headers={"User-Agent": USER_AGENT})

    def series(self, indicator_id: str, countries: list[str], start: int, end: int) -> Series:
        indicator = INDICATORS.get(indicator_id)

        if indicator is None:
            raise DataError(f"Unknown indicator {indicator_id!r}. Known: {', '.join(INDICATORS)}.")

        raw, meta, origin = self._load(indicator)
        column = next(iter(meta.get("columns") or {}), None)
        wanted = set(countries)
        points = []

        for row in csv.DictReader(io.StringIO(raw)):
            code, text = row.get("code") or "", row.get(column) if column else None

            if code in wanted and text not in (None, "") and start <= int(row["year"]) <= end:
                points.append(Point(code, COUNTRIES.get(code, row.get("entity") or code), int(row["year"]), float(text)))

        columns = meta.get("columns") or {}
        source = str((columns.get(column) or {}).get("citationShort") or (meta.get("chart") or {}).get("citation") or "Our World in Data")
        points.sort(key=lambda p: (p.code, p.year))

        return Series(indicator, source, f"{GRAPHER}/{indicator.chart}", points, origin)

    def _load(self, indicator: Indicator) -> tuple[str, dict[str, Any], str]:
        data_file, meta_file = self.cache / f"{indicator.chart}.csv", self.cache / f"{indicator.chart}.meta.json"
        fresh = data_file.is_file() and meta_file.is_file() and time.time() - data_file.stat().st_mtime < self.max_age

        if fresh:
            return data_file.read_text(encoding="utf-8"), json.loads(meta_file.read_text(encoding="utf-8")), "saved copy"

        try:
            query = {"v": "1", "csvType": "full", "useColumnShortNames": "true"}
            data = self._client.get(f"{GRAPHER}/{indicator.chart}.csv", params=query)
            meta = self._client.get(f"{GRAPHER}/{indicator.chart}.metadata.json", params=query)
            data.raise_for_status()
            meta.raise_for_status()
        except httpx2.HTTPError as exc:
            if not (data_file.is_file() and meta_file.is_file()):
                raise DataError(f"Could not download {indicator.title} ({type(exc).__name__}) and there is no saved copy.") from exc

            return data_file.read_text(encoding="utf-8"), json.loads(meta_file.read_text(encoding="utf-8")), "saved copy (download failed)"

        data_file.write_text(data.text, encoding="utf-8")
        meta_file.write_text(meta.text, encoding="utf-8")
        return data.text, meta.json(), "downloaded"

    def close(self) -> None:
        self._client.close()


def read_saved(path: Path) -> list[Point]:
    """The points in a CSV the desk saved (``country,code,year,value``)."""
    with path.open(encoding="utf-8", newline="") as handle:
        return [Point(row["code"], row["country"], int(row["year"]), float(row["value"])) for row in csv.DictReader(handle)]
