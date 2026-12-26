"""The brief the desk writes, and the check of every number in it against the data the tools really fetched."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from insight_desk.catalog import INDICATORS
from insight_desk.data import read_saved


class Finding(BaseModel):
    statement: str = Field(description="One finding in one sentence, with the number in it.")
    country: str = Field(description="ISO3 code of the country the number is about, e.g. NGA.")
    indicator: str = Field(description="The indicator id the number comes from, e.g. mobile_subscriptions.")
    year: int = Field(description="The year of the number.")
    value: float = Field(description="The number exactly as it is in the data file (not rounded more than 1 decimal).")


class Brief(BaseModel):
    title: str
    summary: str = Field(description="The answer in two to four sentences.")
    findings: list[Finding] = Field(min_length=2, max_length=8)
    method: str = Field(description="What was computed and how, in one or two sentences.")
    caveats: list[str] = Field(default_factory=list, max_length=4, description="Gaps in the data or limits of the answer.")
    charts: list[str] = Field(default_factory=list, max_length=3, description="Indicator ids worth a chart.")

    @field_validator("caveats", "charts", mode="before")
    @classmethod
    def _none_is_empty(cls, value: object) -> object:
        return [] if value is None else value  # models often send null for an optional list


@dataclass(frozen=True)
class Check:
    finding: Finding
    status: Literal["matches", "differs", "no data"]
    actual: float | None


def check(brief: Brief, data_folder: Path, *, tolerance: float = 0.01) -> list[Check]:
    """Each finding's number against the file the desk saved for that indicator (1% tolerance, for rounding)."""
    results: list[Check] = []

    for finding in brief.findings:
        path = data_folder / f"{finding.indicator}.csv"
        actual = None

        if finding.indicator in INDICATORS and path.is_file():
            actual = next((p.value for p in read_saved(path) if p.code == finding.country.upper() and p.year == finding.year), None)

        if actual is None:
            results.append(Check(finding, "no data", None))
        elif abs(actual - finding.value) <= max(abs(actual) * tolerance, 0.051):
            results.append(Check(finding, "matches", actual))
        else:
            results.append(Check(finding, "differs", actual))

    return results


def to_markdown(brief: Brief, checks: list[Check] | None = None) -> str:
    marks = {"matches": "checked against the data", "differs": "DIFFERS from the data", "no data": "not in the data"}
    lines = [f"# {brief.title}", "", brief.summary, "", "## Findings", ""]

    for index, finding in enumerate(brief.findings):
        mark = f" ({marks[checks[index].status]})" if checks else ""
        lines.append(f"- {finding.statement} [{finding.country}, {finding.indicator}, {finding.year}: {finding.value:g}]{mark}")

    lines += ["", "## Method", "", brief.method]

    if brief.caveats:
        lines += ["", "## Caveats", "", *[f"- {caveat}" for caveat in brief.caveats]]

    return "\n".join(lines) + "\n"
