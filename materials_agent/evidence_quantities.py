"""Compare reported values at their stated precision and reference state."""

import re
from decimal import Decimal
from itertools import combinations

from pydantic import BaseModel, Field, field_validator

from .material_metadata import UNITS

DECIMAL_TEXT = r"[+-]?(?:[0-9]{1,12}(?:\.[0-9]{1,12})?|\.[0-9]{1,12})(?:[eE][+-]?[0-9]{1,2})?"
UNIT_SCALES = {
    "Å": ("length", Decimal(1)), "nm": ("length", Decimal(10)),
    "eV": ("energy", Decimal(1)), "eV/atom": ("energy_per_atom", Decimal(1)),
    "meV/atom": ("energy_per_atom", Decimal("0.001")), "GPa": ("pressure", Decimal(1)),
}
MEASUREMENT = re.compile(
    r"(?<![\w.+\-])(" + DECIMAL_TEXT + r")\s*(" +
    "|".join(sorted(map(re.escape, UNITS), key=len, reverse=True)) + r")(?![a-zA-Z/])", re.I,
)


class EvidenceClaim(BaseModel):
    evidence_id: str = Field(min_length=1, max_length=180)
    value: str = Field(pattern="^" + DECIMAL_TEXT + "$")
    unit: str = Field(max_length=12)
    reference_state: str | None = Field(default=None, min_length=1, max_length=160, pattern=r"\S")

    @field_validator("unit")
    @classmethod
    def recognized_unit(cls, value):
        unit = UNITS.get(value.casefold())
        if unit is None:
            raise ValueError("未知材料物性单位")
        return unit


def extract_quantity(text: str, unit: str | None) -> str | None:
    if "±" in text or unit is None:
        return None
    numbers = {value for value, matched in MEASUREMENT.findall(text) if UNITS[matched.casefold()] == unit}
    return next(iter(numbers)) if len(numbers) == 1 else None


def value_and_quantum(value: str, factor: Decimal) -> tuple[Decimal, Decimal]:
    number = Decimal(value)
    return number * factor, Decimal(10) ** number.as_tuple().exponent * factor


def check_claim(fields: dict, claim: EvidenceClaim) -> str:
    if not fields.get("value") or not fields.get("unit"):
        return "no_reported_value"
    reference = fields.get("reference_state")
    if fields.get("property") == "formation_energy" or reference or claim.reference_state:
        if not reference or not claim.reference_state:
            return "reference_required"
        if reference.casefold() != claim.reference_state.strip().casefold():
            return "reference_mismatch"
    dimension, factor = UNIT_SCALES[fields["unit"]]
    claim_dimension, claim_factor = UNIT_SCALES[claim.unit]
    if dimension != claim_dimension:
        return "unit_mismatch"
    expected, precision = value_and_quantum(fields["value"], factor)
    supplied, supplied_precision = value_and_quantum(claim.value, claim_factor)
    if abs(expected - supplied) > supplied_precision / 2 + precision / 2:
        return "value_mismatch"
    return "unsupported_precision" if supplied_precision < precision else "verified"


def compare_evidence(hits: list[dict]) -> list[dict]:
    observations = [hit for hit in hits if all((hit.get("material_fields") or {}).get(key)
                    for key in ("formula", "property", "value", "unit"))]
    comparisons = []
    for one, two in combinations(observations, 2):
        left, right = one["material_fields"], two["material_fields"]
        if (left["formula"], left["property"]) != (right["formula"], right["property"]):
            continue
        dimensions = [UNIT_SCALES[item["unit"]][0] for item in (left, right)]
        if dimensions[0] != dimensions[1]:
            status = "unit_mismatch"
        else:
            actual, precision = value_and_quantum(left["value"], UNIT_SCALES[left["unit"]][1])
            other, other_precision = value_and_quantum(right["value"], UNIT_SCALES[right["unit"]][1])
            if abs(actual - other) <= (precision + other_precision) / 2:
                continue
            keys = ("temperature_k", "method", "condition", "reference_state")
            status = "conditions_differ" if any(left.get(key) != right.get(key) for key in keys) else "reported_values_differ"
        comparisons.append({
            "status": status,
            "sources": [{"id": item["id"], "title": item["title"], "url": item["url"],
                         "material_fields": item["material_fields"]} for item in (one, two)],
        })
    return comparisons
