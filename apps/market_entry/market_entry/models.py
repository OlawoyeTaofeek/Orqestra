"""What the desk produces: a typed memo, a reviewer's verdict, and checks of every number against the data."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from market_entry.data import read_saved


class KeyNumber(BaseModel):
    """One number quoted from the downloaded data, exactly as saved."""

    indicator: str = Field(description="Indicator id, e.g. internet_users.")
    country: str = Field(description="ISO3 code, e.g. KEN.")
    year: int
    value: float


class Source(BaseModel):
    """A page or dataset the memo relies on: a real address a reader can open."""

    title: str
    url: str = Field(description="The http(s) address the researcher cited.")

    @field_validator("url")
    @classmethod
    def _real_address(cls, value: str) -> str:
        if not value.startswith(("https://", "http://")) or "." not in value.split("//", 1)[1].split("/", 1)[0]:
            raise ValueError("a source must be a web address (https://...) a researcher or the data scout cited; never invent one")
        return value


class LocalizeRequest(BaseModel):
    """What the localizer needs."""

    language: str = Field(description="The language to write in, e.g. Swahili, French, Yoruba.")
    text: str = Field(description="The recommendation and key reasons to summarise, in English.")


class ReviewRequest(BaseModel):
    """What the risk reviewer needs: the draft and the evidence behind it."""

    draft_memo: str = Field(description="The draft memo as JSON.")
    evidence: str = Field(description="What macro_analyst, regulation_researcher and competition_researcher reported, with their URLs.")


class MarketAssessment(BaseModel):
    country: str = Field(description="ISO3 code.")
    attractiveness: int = Field(ge=1, le=5, description="1 = avoid, 5 = enter first.")
    summary: str = Field(description="Why, in two or three sentences.")
    key_numbers: list[KeyNumber] = Field(default_factory=list)
    regulation: str = Field(description="Licences, regulators and rules that apply, with what is uncertain.")
    competition: str = Field(description="Main competitors and how the market is served today.")
    entry_mode: str = Field(description="How to enter: partner, licence, acquisition, agent network...")

    @field_validator("key_numbers", mode="before")
    @classmethod
    def _none_is_empty(cls, value: object) -> object:
        return [] if value is None else value


class Memo(BaseModel):
    """The deliverable: a recommendation a founder or board can act on."""

    title: str
    question: str
    recommendation: str = Field(description="Which market first, and why, in plain words.")
    markets: list[MarketAssessment]
    risks: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    local_language: str | None = Field(default=None, description="Language of local_summary, when one was asked for.")
    local_summary: str | None = None

    @field_validator("risks", "next_steps", "sources", mode="before")
    @classmethod
    def _none_is_empty(cls, value: object) -> object:
        return [] if value is None else value


class Review(BaseModel):
    """The risk reviewer's verdict on a draft memo."""

    verdict: Literal["ready", "revise"]
    issues: list[str] = Field(default_factory=list, description="What must change before publishing, most serious first.")


class Check(BaseModel):
    """One quoted number compared with the saved data (1% tolerance for rounding)."""

    number: KeyNumber
    status: Literal["matches", "differs", "not in data"]
    actual: float | None = None


def check(memo: Memo, data_folder: Path) -> list[Check]:
    checks = []

    for market in memo.markets:
        for number in market.key_numbers:
            path = data_folder / f"{number.indicator}.csv"
            points = read_saved(path) if path.is_file() else []
            actual = next((p.value for p in points if p.code == number.country.upper() and p.year == number.year), None)

            if actual is None:
                checks.append(Check(number=number, status="not in data"))
            else:
                close = abs(actual - number.value) <= max(abs(actual) * 0.01, 0.01)
                checks.append(Check(number=number, status="matches" if close else "differs", actual=actual))

    return checks


def to_markdown(memo: Memo, checks: list[Check]) -> str:
    verified = {(c.number.indicator, c.number.country, c.number.year): c for c in checks}
    lines = [f"# {memo.title}", "", f"**Question.** {memo.question}", "", "## Recommendation", "", memo.recommendation, ""]

    for market in sorted(memo.markets, key=lambda m: -m.attractiveness):
        lines += [f"## {market.country}: {'★' * market.attractiveness}{'☆' * (5 - market.attractiveness)}", "", market.summary, ""]

        if market.key_numbers:
            lines += ["| Indicator | Year | Value | Checked |", "|---|---:|---:|---|"]
            for n in market.key_numbers:
                found = verified.get((n.indicator, n.country, n.year))
                lines.append(f"| {n.indicator} | {n.year} | {n.value:,.2f} | {found.status if found else 'not checked'} |")
            lines.append("")

        lines += [f"**Regulation.** {market.regulation}", "", f"**Competition.** {market.competition}", "", f"**Entry mode.** {market.entry_mode}", ""]

    for heading, items in (("Risks", memo.risks), ("Next steps", memo.next_steps)):
        if items:
            lines += [f"## {heading}", "", *[f"- {item}" for item in items], ""]

    if memo.local_summary:
        lines += [f"## Summary ({memo.local_language or 'local language'})", "", memo.local_summary, ""]

    if memo.sources:
        lines += ["## Sources", "", *[f"- [{s.title}]({s.url})" for s in memo.sources], ""]

    return "\n".join(lines)
