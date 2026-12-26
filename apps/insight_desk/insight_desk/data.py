"""Real data, kept locally: Our World in Data CSVs, downloaded once and reused (works offline after the first fetch).

A slow or broken connection is normal, so a download that fails falls back to the last copy on disk, and says so.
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
from insight_desk.catalog import COUNTRIES, INDICATORS, Indicator

GRAPHER = "https://ourworldindata.org/grapher"
USER_AGENT = "insight-desk/1.0 (data reader; python-httpx2)"  # generic: says nothing about who runs it


class DataError(Exception):
    """The data could not be had (no connection and no saved copy, or an unknown indicator)."""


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
    fetched_at: float = 0.0

    def value(self, code: str, year: int) -> float | None:
        return next((p.value for p in self.points if p.code == code and p.year == year), None)

    def to_csv(self) -> str:
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["country", "code", "year", "value"])
        writer.writerows([p.country, p.code, p.year, p.value] for p in self.points)
        return out.getvalue()


class OpenData:
    """Downloads indicator series and keeps a copy in ``cache``.

    Args:
        cache: Folder for downloaded files.
        client: Your own ``httpx2.Client`` (tests pass one with a fake transport).
        max_age_hours: A saved copy younger than this is used without asking the server.
    """

    def __init__(self, cache: Path, *, client: httpx2.Client | None = None, max_age_hours: float = 24.0) -> None:
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.max_age = max_age_hours * 3600
        self._client = client or httpx2.Client(timeout=30.0, verify=oq.tools.system_trust(), headers={"User-Agent": USER_AGENT})

    def series(self, indicator_id: str, countries: list[str], start: int, end: int) -> Series:
        indicator = INDICATORS.get(indicator_id)

        if indicator is None:
            raise DataError(f"Unknown indicator {indicator_id!r}. Known: {', '.join(INDICATORS)}.")

        raw, meta, origin, fetched_at = self._load(indicator)
        column = next(iter(meta.get("columns") or {}), None)
        wanted = set(countries)
        points: list[Point] = []

        for row in csv.DictReader(io.StringIO(raw)):
            code = row.get("code") or ""

            if code not in wanted:
                continue

            value_text = row.get(column) if column else None

            if value_text in (None, ""):
                continue

            year = int(row["year"])

            if start <= year <= end:
                points.append(Point(code=code, country=COUNTRIES.get(code, row.get("entity") or code), year=year, value=float(value_text)))

        chart = meta.get("chart") or {}
        columns = meta.get("columns") or {}
        source = str((columns.get(column) or {}).get("citationShort") or chart.get("citation") or "Our World in Data")
        points.sort(key=lambda p: (p.code, p.year))

        return Series(indicator=indicator, source=source, url=f"{GRAPHER}/{indicator.chart}", points=points, origin=origin, fetched_at=fetched_at)

    def _load(self, indicator: Indicator) -> tuple[str, dict[str, Any], str, float]:
        data_file = self.cache / f"{indicator.chart}.csv"
        meta_file = self.cache / f"{indicator.chart}.meta.json"
        fresh = data_file.is_file() and meta_file.is_file() and time.time() - data_file.stat().st_mtime < self.max_age

        if not fresh:
            try:
                query = {"v": "1", "csvType": "full", "useColumnShortNames": "true"}
                data = self._client.get(f"{GRAPHER}/{indicator.chart}.csv", params=query)
                meta = self._client.get(f"{GRAPHER}/{indicator.chart}.metadata.json", params=query)
                data.raise_for_status()
                meta.raise_for_status()
                data_file.write_text(data.text, encoding="utf-8")
                meta_file.write_text(meta.text, encoding="utf-8")
                return data.text, meta.json(), "downloaded", time.time()
            except (httpx2.HTTPError, ValueError) as exc:
                if not (data_file.is_file() and meta_file.is_file()):
                    raise DataError(f"Could not download {indicator.title} ({type(exc).__name__}) and there is no saved copy.") from exc

            origin = "saved copy (download failed)"  # a slow or broken connection: the last copy, labelled
        else:
            origin = "saved copy"

        return data_file.read_text(encoding="utf-8"), json.loads(meta_file.read_text(encoding="utf-8")), origin, data_file.stat().st_mtime

    def close(self) -> None:
        self._client.close()


def read_saved(path: Path) -> list[Point]:
    """The points in a CSV the desk saved (``country,code,year,value``)."""
    with path.open(encoding="utf-8", newline="") as handle:
        return [Point(code=row["code"], country=row["country"], year=int(row["year"]), value=float(row["value"])) for row in csv.DictReader(handle)]
