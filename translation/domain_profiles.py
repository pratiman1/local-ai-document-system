"""
translation/domain_profiles.py
------------------------------
Domain profile configuration for isolating domain-specific translation rules,
glossaries, quality checks, and LLM post-editor prompts.

Profiles:
- "general": Neutral default profile for general documents. Applies language-appropriate
  formatting, entity preservation, and universal cleanup without injecting hospitality
  terminology, hotel acronyms, or hospitality-specific forbidden-term errors.
- "hospitality": Opt-in profile for hospitality/hotel management textbooks and documents.
  Enables hospitality_en_hi.json glossary, hospitality acronym expansions (PMS/POS/GDS/CRS),
  hospitality Hindi rules (visitor/guest, front office, city ledger, etc.), and hotel-textbook
  quality checks and post-editor prompts.
"""

from typing import Optional

DEFAULT_DOMAIN_PROFILE = "general"
HOSPITALITY_DOMAIN_PROFILE = "hospitality"
STEM_DOMAIN_PROFILE = "stem"

VALID_DOMAIN_PROFILES = frozenset({
    DEFAULT_DOMAIN_PROFILE,
    HOSPITALITY_DOMAIN_PROFILE,
    STEM_DOMAIN_PROFILE,
})


def normalize_domain_profile(
    domain_profile: Optional[str] = None,
    *,
    default: str = DEFAULT_DOMAIN_PROFILE,
) -> str:
    """
    Normalizes and validates a domain profile identifier.
    Raises ValueError on unsupported domain profiles.
    """
    if domain_profile is None:
        return default
    if not isinstance(domain_profile, str):
        raise ValueError(
            f"Invalid domain_profile '{domain_profile}'. Allowed values: 'general', 'hospitality', 'stem'."
        )
    cleaned = domain_profile.strip().lower()
    if not cleaned:
        return default
    if cleaned not in VALID_DOMAIN_PROFILES:
        raise ValueError(
            f"Invalid domain_profile '{domain_profile}'. Allowed values: 'general', 'hospitality', 'stem'."
        )
    return cleaned


def is_hospitality_profile(domain_profile: Optional[str]) -> bool:
    """Returns True only when the explicitly selected domain profile is 'hospitality'."""
    return normalize_domain_profile(domain_profile) == HOSPITALITY_DOMAIN_PROFILE


def is_stem_profile(domain_profile: Optional[str]) -> bool:
    """Returns True only when the explicitly selected domain profile is 'stem'."""
    return normalize_domain_profile(domain_profile) == STEM_DOMAIN_PROFILE
