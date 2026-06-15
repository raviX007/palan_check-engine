"""Output guard — citation validation against the section registry.

The registry is built during ingestion and maps each known regulation to
the set of section/article identifiers that actually exist in the corpus.

At app startup call load_registry() once.
After LLM generation call validate_citations(answer_text).
"""
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Registry: {"dpdp": {"1", "2", "3(1)", ...}, "gdpr": {"1", ..., "99"}, ...}
_REGISTRY: dict[str, set[str]] = {}

_REGISTRY_PATH = Path(__file__).parents[2] / "data" / "section_registry.json"

_LAW_RE = re.compile(r"\b(DPDP|GDPR|Labour\s+Code|AI\s+Act)\b", re.IGNORECASE)
_SECTION_RE = re.compile(
    r"(?:Section|Article|Sec\.?|Art\.?|Rule)\s+([\d]+(?:[A-Z])?(?:\([^)]{1,10}\))*)",
    re.IGNORECASE,
)


def load_registry(registry: dict[str, set[str]] | None = None) -> None:
    """Load known sections from a dict or from data/section_registry.json."""
    global _REGISTRY
    if registry is not None:
        _REGISTRY = registry
        logger.info("[output_guard] registry loaded (%d laws)", len(_REGISTRY))
        return

    if _REGISTRY_PATH.exists():
        raw = json.loads(_REGISTRY_PATH.read_text())
        _REGISTRY = {law: set(sections) for law, sections in raw.items()}
        logger.info("[output_guard] registry loaded from file (%d laws)", len(_REGISTRY))
    else:
        logger.warning("[output_guard] no section_registry.json found — citation check disabled")


def register_section(law: str, section_ref: str) -> None:
    """Add a section to the in-memory registry (called during ingestion)."""
    _REGISTRY.setdefault(law.lower(), set()).add(section_ref)


def save_registry() -> None:
    """Persist the current registry to data/section_registry.json."""
    _REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    serialisable = {law: sorted(sections) for law, sections in _REGISTRY.items()}
    _REGISTRY_PATH.write_text(json.dumps(serialisable, indent=2))
    logger.info("[output_guard] registry saved to %s", _REGISTRY_PATH)


@dataclass
class OutputGuardResult:
    safe: bool
    flagged_citations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _ref_in_registry(section_ref: str) -> bool:
    """Return True if section_ref (or its base number) exists in any law's registry."""
    base_match = re.match(r"^(\d+)", section_ref)
    base = base_match.group(1) if base_match else section_ref
    return any(
        section_ref in sections or base in sections
        for sections in _REGISTRY.values()
    )


def validate_citations(answer: str) -> OutputGuardResult:
    """Check citations in the answer against the section registry.

    Only flags section references that appear in the same sentence as a known
    law name (DPDP, GDPR, Labour Code, AI Act). Standalone 'Section N' phrases
    without a law qualifier are ignored to avoid false positives.

    If the registry is empty the guard is skipped entirely.
    """
    if not _REGISTRY:
        return OutputGuardResult(safe=True)

    flagged: list[str] = []
    warnings: list[str] = []

    # Split on sentence boundaries so each sentence is checked independently
    sentences = re.split(r"(?<=[.!?])\s+", answer)
    for sentence in sentences:
        if not _LAW_RE.search(sentence):
            continue  # no law name in this sentence — skip
        for match in _SECTION_RE.finditer(sentence):
            ref = match.group(1)
            if not _ref_in_registry(ref):
                label = f"Section {ref}"
                if label not in flagged:
                    flagged.append(label)
                    warnings.append(
                        f"'{label}' could not be verified in the regulatory corpus — "
                        "this may be a hallucination."
                    )

    return OutputGuardResult(safe=len(flagged) == 0, flagged_citations=flagged, warnings=warnings)
