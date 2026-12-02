"""Conservative filters for reported material properties and their conditions."""

import re
from typing import Literal

from ase.data import atomic_numbers
from ase.formula import Formula
from pydantic import BaseModel, Field, field_validator

Property = Literal["lattice_constant", "bulk_modulus", "formation_energy", "band_gap"]
Method = Literal["experiment", "dft", "emt", "morse", "mace"]
PROPERTY_NAMES = {
    "lattice_constant": "晶格常数 lattice constant",
    "bulk_modulus": "体模量 bulk modulus",
    "formation_energy": "形成能 formation energy",
    "band_gap": "带隙 band gap",
}
METHOD_NAMES = {
    "experiment": r"实验|衍射|\bexperiment(?:al)?\b|\b(?:xrd|diffraction)\b",
    "dft": r"\b(?:dft|pbe)\b|density.functional|密度泛函",
    "emt": r"\bemt\b",
    "morse": r"\bmorse\b",
    "mace": r"\bmace\b",
}
UNITS = {"å": "Å", "angstrom": "Å", "ångström": "Å", "埃": "Å", "nm": "nm", "ev": "eV",
         "ev/atom": "eV/atom", "mev/atom": "meV/atom", "gpa": "GPa"}


class MaterialFilters(BaseModel):
    element: str | None = Field(default=None, min_length=1, max_length=2)
    formula: str | None = Field(default=None, min_length=1, max_length=48)
    space_group: int | None = Field(default=None, ge=1, le=230)
    property: Property | None = None
    unit: str | None = Field(default=None, max_length=12)
    method: Method | None = None
    temperature_k: float | None = Field(default=None, ge=0, le=10_000)
    condition: str | None = Field(default=None, min_length=1, max_length=120)

    @field_validator("formula")
    @classmethod
    def validated_formula(cls, value):
        if value is None:
            return None
        formula = Formula(value, strict=True)
        counts = formula.count()
        if not counts or any(count <= 0 for count in counts.values()):
            raise ValueError("无效化学式")
        return formula.format("hill")

    @field_validator("element")
    @classmethod
    def validated_element(cls, value):
        if value is not None and not atomic_numbers.get(value.capitalize()):
            raise ValueError("无效元素符号")
        return value.capitalize() if value else None

    @field_validator("unit")
    @classmethod
    def validated_unit(cls, value):
        if value is None:
            return None
        unit = UNITS.get(value.casefold())
        if unit is None:
            raise ValueError("未知材料物性单位")
        return unit


def unique(values) -> str | None:
    items = set(values)
    return next(iter(items)) if len(items) == 1 else None


def material_metadata(text: str, explicit: dict | None = None) -> dict:
    properties = (name for name, aliases in PROPERTY_NAMES.items()
                  if aliases.split(" ", 1)[0] in text or aliases.split(" ", 1)[1] in text.casefold())
    methods = (name for name, pattern in METHOD_NAMES.items() if re.search(pattern, text, re.IGNORECASE))
    field = {
        "formula": unique(re.findall(r"(?:化学式|\bformula)\s*[=:：]\s*([A-Za-z0-9()]{1,48})", text)),
        "space_group": unique(re.findall(r"(?:空间群|space group)\s*(?:no\.?|[=:：])?\s*([1-9]\d{0,2})\b", text, re.I)),
        "property": unique(properties),
        "method": unique(methods),
        "unit": unique(UNITS[unit.casefold()] for unit in re.findall(
            r"(?<=\d)\s*(Å|angstrom|ångström|埃|nm|meV/atom|eV/atom|eV|GPa)(?![a-zA-Z/])", text, re.I)),
        "temperature_k": unique(re.findall(r"\b(\d{1,4}(?:\.\d+)?)\s*K\b", text)),
    }
    verified = {}
    for key, value in field.items():
        if value is not None:
            try:
                verified[key] = getattr(MaterialFilters.model_validate({key: value}), key)
            except ValueError:
                pass
    if explicit:
        verified.update(explicit)
    if "formula" in verified:
        verified["elements"] = sorted(Formula(verified["formula"]).count())
    if "element" in verified:
        verified["elements"] = sorted({verified.pop("element"), *verified.get("elements", ())})
    return verified


def matches_material(metadata: dict, filters: dict) -> bool:
    for key, value in filters.items():
        if key == "element":
            if value not in metadata.get("elements", ()):
                return False
        elif key == "condition":
            if value.casefold() not in metadata.get("condition", "").casefold():
                return False
        elif metadata.get(key) != value:
            return False
    return True
