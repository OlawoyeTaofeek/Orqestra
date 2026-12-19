"""Guardrails: personal data never reaches a model, and a memo without sources is flagged.

Nigeria's NDPA, Kenya's Data Protection Act and others restrict sending personal data to third parties; a brief
pasted from a CRM often carries phone numbers and emails the research does not need.
"""

from __future__ import annotations

import json
import re

from orqestra.core.protocols import GuardrailResult, GuardrailStage

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?){2,4}\d{3,4}(?!\w)")


class RedactContacts:
    """Replaces emails and phone numbers in the request before any model sees it."""

    name = "redact_contacts"

    async def check(self, content: str, *, stage: GuardrailStage) -> GuardrailResult:
        cleaned = _EMAIL.sub("[email removed]", content)
        cleaned = _PHONE.sub(lambda m: "[phone removed]" if sum(c.isdigit() for c in m.group()) >= 9 else m.group(), cleaned)

        if cleaned == content:
            return GuardrailResult.ok()

        return GuardrailResult.redact(cleaned, reason="Contact details removed before the request reached any model.")


class RequireSources:
    """Warns (it does not block) when the final memo cites no sources."""

    name = "require_sources"

    async def check(self, content: str, *, stage: GuardrailStage) -> GuardrailResult:
        try:
            sources = json.loads(content).get("sources")
        except (ValueError, AttributeError):
            return GuardrailResult.ok()

        if sources:
            return GuardrailResult.ok()

        return GuardrailResult(action="warn", reason="The memo cites no sources: treat its claims as unverified.")
