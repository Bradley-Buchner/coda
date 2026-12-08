"""Prompted agents choosing ICD-11 or ICD-10 codes of adult causes of death.

The ICD-10 agents are the ICD-11 agents with the causes' ICD-10 codes, ICD-10
chain codes, and their prompts asking for ICD-10 codes; nothing else differs.
"""

import csv
import json
import os
from functools import lru_cache

import yaml

from coda.inference.champs_prompted.base_agent import PROMPTS_DIR, read_prompt
from coda.inference.champs_prompted.icd11_agent import (
    ChampsPromptedIcd11SinglePassAgent,
    ChampsPromptedIcd11TwoPassAgent,
)
from coda.resources import get_resource_path

# Upper age bounds in days of the adult age groups
ADULT_AGE_GROUP_LIMITS = [
    (40 * 365.25, "young_adult"),
    (65 * 365.25, "middle_aged"),
    (float("inf"), "older_adult"),
]


@lru_cache
def load_adult_labels(sex=None, coding="icd11"):
    """Return the code-to-cause labels of adult causes for a sex, with their
    ICD-11 codes or, for coding "icd10", their ICD-10 codes.

    Causes restricted to one sex are left out for the other, all causes are
    kept when the sex is unknown.
    """
    with open(get_resource_path(os.path.join("adult", "causes.csv"))) as fh:
        return {row[f"{coding}_code"]: row["cause"]
                for row in csv.DictReader(fh)
                if row["sex"] in ("any", sex)
                or sex not in ("female", "male")}


def load_adult_chain_labels(coding="icd11"):
    """Return the ICD-11 (or, for coding "icd10", ICD-10) code-to-name labels
    of adult causal chain links.

    The ICD-10 labels match the ICD-11 ones through WHO's ICD-11 to ICD-10 map
    in the KG, except where it gives a block or a code of another condition,
    or no single code, and those were matched by hand. Obstruction of the
    small and of the large intestine share K56.6, so there is one label fewer.
    """
    name = "icd10_chain_labels.json" if coding == "icd10" \
        else "icd_chain_labels.json"
    with open(get_resource_path(os.path.join("adult", name))) as fh:
        return json.load(fh)


def icd10_prompt(prompt):
    """Return an ICD-11 agent's prompt asking for ICD-10 codes instead."""
    return prompt.replace("ICD-11", "ICD-10")


class AdultIcd11Mixin:
    """Adult causes and guidance for the ICD-11 prompted agents."""

    clinical_guidance = read_prompt("icd11_adult/clinical_guidance.txt")
    age_group_limits = ADULT_AGE_GROUP_LIMITS
    age_group_guidance = yaml.safe_load(
        (PROMPTS_DIR / "icd11_adult" / "age_group_guidance.yaml").read_text())
    chain_labels = load_adult_chain_labels()

    def allowed_labels(self, group):
        profile = self.metadata.profile
        return load_adult_labels(profile.sex if profile else None)


class AdultIcd11SinglePassAgent(AdultIcd11Mixin,
                                ChampsPromptedIcd11SinglePassAgent):
    """Adult ICD-11 agent reasoning and ranking codes in one call."""


class AdultIcd11TwoPassAgent(AdultIcd11Mixin, ChampsPromptedIcd11TwoPassAgent):
    """Adult ICD-11 agent reasoning in free text, then ranking codes."""


class AdultIcd10Mixin(AdultIcd11Mixin):
    """AdultIcd11Mixin with the causes' ICD-10 codes and ICD-10 chain codes."""

    coding_system = "icd10"
    chain_labels = load_adult_chain_labels("icd10")

    def allowed_labels(self, group):
        profile = self.metadata.profile
        return load_adult_labels(profile.sex if profile else None, "icd10")


class AdultIcd10SinglePassAgent(AdultIcd10Mixin,
                                ChampsPromptedIcd11SinglePassAgent):
    """Adult ICD-10 agent reasoning and ranking codes in one call."""

    system_prompt = icd10_prompt(
        ChampsPromptedIcd11SinglePassAgent.system_prompt)


class AdultIcd10TwoPassAgent(AdultIcd10Mixin, ChampsPromptedIcd11TwoPassAgent):
    """Adult ICD-10 agent reasoning in free text, then ranking codes."""

    pass1_system_prompt = icd10_prompt(
        ChampsPromptedIcd11TwoPassAgent.pass1_system_prompt)
    pass2_system_prompt = icd10_prompt(
        ChampsPromptedIcd11TwoPassAgent.pass2_system_prompt)
    pass2_instruction = icd10_prompt(
        ChampsPromptedIcd11TwoPassAgent.pass2_instruction)
