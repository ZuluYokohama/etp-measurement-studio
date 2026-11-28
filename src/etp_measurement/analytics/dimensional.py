"""Exact rational dimensional algebra (Q^7 x R_{>0}) and SI metrology units."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

PLANCK_TIME_S: float = 5.391247e-44
MAX_TICK_ABS: int = 1 << 62


def _reject_bool(value: object, name: str) -> None:
    """Reject boolean inputs where numeric values are expected."""
    if isinstance(value, bool):
        raise ValueError(f"{name} cannot be a bool.")


class QFraction:
    """Exact rational number reduced via gcd with canonical positive denominator."""

    __slots__ = ("num", "den")

    def __init__(self, num: int, den: int = 1) -> None:
        """Initialize a reduced rational number with strictly positive denominator."""
        _reject_bool(num, "num")
        _reject_bool(den, "den")
        if not isinstance(num, int) or not isinstance(den, int):
            raise TypeError("QFraction requires integer numerator and denominator.")
        if den == 0:
            raise ZeroDivisionError("Unit dimension denominator cannot be zero.")
        divisor = math.gcd(num, den)
        if den < 0:
            divisor = -divisor
        self.num: int = num // divisor
        self.den: int = den // divisor

    @classmethod
    def _coerce(cls, other: object) -> QFraction | None:
        """Coerce non-bool integers or QFraction instances into QFraction."""
        if isinstance(other, QFraction):
            return other
        if isinstance(other, int) and not isinstance(other, bool):
            return cls(other, 1)
        return None

    def __add__(self, other: object) -> QFraction:
        """Return the exact rational sum self + other."""
        rhs = self._coerce(other)
        if rhs is None:
            return NotImplemented
        return QFraction(self.num * rhs.den + rhs.num * self.den, self.den * rhs.den)

    def __radd__(self, other: object) -> QFraction:
        """Return the exact rational sum other + self."""
        return self.__add__(other)

    def __sub__(self, other: object) -> QFraction:
        """Return the exact rational difference self - other."""
        rhs = self._coerce(other)
        if rhs is None:
            return NotImplemented
        return QFraction(self.num * rhs.den - rhs.num * self.den, self.den * rhs.den)

    def __rsub__(self, other: object) -> QFraction:
        """Return the exact rational difference other - self."""
        rhs = self._coerce(other)
        if rhs is None:
            return NotImplemented
        return rhs.__sub__(self)

    def __mul__(self, other: object) -> QFraction:
        """Return the exact rational product self * other."""
        rhs = self._coerce(other)
        if rhs is None:
            return NotImplemented
        return QFraction(self.num * rhs.num, self.den * rhs.den)

    def __rmul__(self, other: object) -> QFraction:
        """Return the exact rational product other * self."""
        return self.__mul__(other)

    def __truediv__(self, other: object) -> QFraction:
        """Return the exact rational quotient self / other."""
        rhs = self._coerce(other)
        if rhs is None:
            return NotImplemented
        if rhs.num == 0:
            raise ZeroDivisionError("Cannot divide QFraction by zero.")
        return QFraction(self.num * rhs.den, self.den * rhs.num)

    def __rtruediv__(self, other: object) -> QFraction:
        """Return the exact rational quotient other / self."""
        lhs = self._coerce(other)
        if lhs is None:
            return NotImplemented
        return lhs.__truediv__(self)

    def __neg__(self) -> QFraction:
        """Return the additive inverse -self."""
        return QFraction(-self.num, self.den)

    def __eq__(self, other: object) -> bool:
        """Check exact rational equality against QFraction or non-bool int."""
        rhs = self._coerce(other)
        if rhs is None:
            return False
        return self.num == rhs.num and self.den == rhs.den

    def __hash__(self) -> int:
        """Return a canonical hash consistent with reduced numerator and denominator."""
        return hash((self.num, self.den))

    def __repr__(self) -> str:
        """Return canonical string representation."""
        return f"{self.num}" if self.den == 1 else f"{self.num}/{self.den}"

    def to_float(self) -> float:
        """Convert this exact rational number to a Python float."""
        return float(self.num) / float(self.den)


class SIUnit:
    """Formal element of the dimensional group Q^7 x R_{>0} (m, kg, s, A, K, mol, cd)."""

    __slots__ = ("dims", "scale", "symbol")

    def __init__(
        self,
        dims: Iterable[int | QFraction],
        scale: float = 1.0,
        symbol: str = "",
    ) -> None:
        """Initialize an SIUnit with 7 rational exponents and strictly positive finite scale."""
        raw_dims = tuple(dims)
        if len(raw_dims) != 7:
            raise ValueError(f"SIUnit requires exactly 7 base dimensions, got {len(raw_dims)}.")
        parsed_dims: list[QFraction] = []
        for idx, elem in enumerate(raw_dims):
            _reject_bool(elem, f"dims[{idx}]")
            if isinstance(elem, QFraction):
                parsed_dims.append(elem)
            elif isinstance(elem, int):
                parsed_dims.append(QFraction(elem, 1))
            else:
                raise TypeError(f"SIUnit dimension exponent at index {idx} must be int or QFraction.")

        _reject_bool(scale, "scale")
        if not isinstance(scale, (int, float)):
            raise TypeError("SIUnit scale must be a real number.")
        scale_val = float(scale)
        if not math.isfinite(scale_val) or scale_val <= 0.0:
            raise ValueError(f"SIUnit scale must be finite and > 0.0, got {scale!r}.")

        self.dims: tuple[QFraction, ...] = tuple(parsed_dims)
        self.scale: float = scale_val
        self.symbol: str = str(symbol)

    def same_dims(self, other: SIUnit) -> bool:
        """Return True iff other is an SIUnit with identical 7D rational exponents."""
        if not isinstance(other, SIUnit):
            raise TypeError("same_dims expects an SIUnit instance.")
        return self.dims == other.dims

    def __mul__(self, other: object) -> SIUnit:
        """Multiply two SIUnit quantities by adding dimension exponents and multiplying scales."""
        if not isinstance(other, SIUnit):
            return NotImplemented
        new_dims = tuple(a + b for a, b in zip(self.dims, other.dims, strict=True))
        sym = f"({self.symbol}*{other.symbol})" if self.symbol and other.symbol else (self.symbol or other.symbol)
        return SIUnit(new_dims, self.scale * other.scale, sym)

    def __truediv__(self, other: object) -> SIUnit:
        """Divide two SIUnit quantities by subtracting dimension exponents and dividing scales."""
        if not isinstance(other, SIUnit):
            return NotImplemented
        new_dims = tuple(a - b for a, b in zip(self.dims, other.dims, strict=True))
        sym = f"({self.symbol}/{other.symbol})" if self.symbol and other.symbol else (self.symbol or other.symbol)
        return SIUnit(new_dims, self.scale / other.scale, sym)

    def __pow__(self, exponent: int | QFraction) -> SIUnit:
        """Raise this SIUnit to an integer or QFraction rational exponent."""
        _reject_bool(exponent, "exponent")
        if isinstance(exponent, QFraction):
            exp_q = exponent
        elif isinstance(exponent, int):
            exp_q = QFraction(exponent, 1)
        else:
            raise TypeError("SIUnit exponent must be int or QFraction.")
        new_dims = tuple(d * exp_q for d in self.dims)
        try:
            new_scale = self.scale ** exp_q.to_float()
        except OverflowError as exc:
            raise ValueError(f"SIUnit scale overflow on exponentiation: {self.scale!r} ** {exp_q}.") from exc
        if not math.isfinite(new_scale) or new_scale <= 0.0:
            raise ValueError(f"SIUnit scale out of finite positive range on exponentiation: {new_scale!r}.")
        sym = f"({self.symbol})^{exp_q}" if self.symbol else ""
        return SIUnit(new_dims, new_scale, sym)

    def __add__(self, other: object) -> SIUnit:
        """Add two dimensionally compatible SIUnit quantities, raising ValueError on mismatch."""
        if not isinstance(other, SIUnit):
            raise TypeError("Cannot add SIUnit with non-SIUnit object.")
        if not self.same_dims(other):
            raise ValueError(f"Dimensional mismatch on addition: {self.dims} vs {other.dims}.")
        return SIUnit(self.dims, self.scale, self.symbol)

    def __sub__(self, other: object) -> SIUnit:
        """Subtract two dimensionally compatible SIUnit quantities, raising ValueError on mismatch."""
        if not isinstance(other, SIUnit):
            raise TypeError("Cannot subtract SIUnit with non-SIUnit object.")
        if not self.same_dims(other):
            raise ValueError(f"Dimensional mismatch on subtraction: {self.dims} vs {other.dims}.")
        return SIUnit(self.dims, self.scale, self.symbol)

    def __eq__(self, other: object) -> bool:
        """Check equality of 7D rational dimensions and unit scale within floating tolerance."""
        if not isinstance(other, SIUnit):
            return False
        return self.dims == other.dims and math.isclose(self.scale, other.scale, rel_tol=1e-12, abs_tol=0.0)

    def __repr__(self) -> str:
        """Return a readable representation showing symbol, scale, and exponents."""
        dims_str = ",".join(str(d) for d in self.dims)
        label = self.symbol or "unit"
        return f"SIUnit({label!r}, dims=({dims_str}), scale={self.scale:.6g})"


def assert_unit(actual: SIUnit, expected: SIUnit, label: str = "") -> None:
    """Assert that actual and expected have identical SI dimensional exponents."""
    if not isinstance(actual, SIUnit) or not isinstance(expected, SIUnit):
        raise TypeError("assert_unit requires SIUnit instances.")
    if not actual.same_dims(expected):
        prefix = f"[{label}] " if label else ""
        raise ValueError(f"{prefix}Dimensional mismatch: got {actual.dims} ({actual.symbol}), expected {expected.dims} ({expected.symbol}).")


# Canonical metrology units in (m, kg, s, A, K, mol, cd)
DIMENSIONLESS = SIUnit((0, 0, 0, 0, 0, 0, 0), 1.0, "1")
SECOND = SIUnit((0, 0, 1, 0, 0, 0, 0), 1.0, "s")
METER = SIUnit((1, 0, 0, 0, 0, 0, 0), 1.0, "m")
KG = SIUnit((0, 1, 0, 0, 0, 0, 0), 1.0, "kg")
KG_M3 = SIUnit((-3, 1, 0, 0, 0, 0, 0), 1.0, "kg/m^3")
BBL = SIUnit((3, 0, 0, 0, 0, 0, 0), 0.158987294928, "bbl")
MCF = SIUnit((3, 0, 0, 0, 0, 0, 0), 28.316846592, "Mcf")
MMBTU = SIUnit((2, 1, -2, 0, 0, 0, 0), 1.05505585262e9, "MMBtu")
PSIA = SIUnit((-1, 1, -2, 0, 0, 0, 0), 6894.757293168, "psia")
PSIG = SIUnit((-1, 1, -2, 0, 0, 0, 0), 6894.757293168, "psig")
RANKINE = SIUnit((0, 0, 0, 0, 1, 0, 0), 5.0 / 9.0, "R")

UNIT_REGISTRY: dict[str, SIUnit] = {
    "1": DIMENSIONLESS,
    "DIMENSIONLESS": DIMENSIONLESS,
    "S": SECOND,
    "SECOND": SECOND,
    "M": METER,
    "METER": METER,
    "KG": KG,
    "KG/M^3": KG_M3,
    "KG_M3": KG_M3,
    "BBL": BBL,
    "MCF": MCF,
    "MMBTU": MMBTU,
    "PSIA": PSIA,
    "PSIG": PSIG,
    "R": RANKINE,
    "RANKINE": RANKINE,
}


def get_unit(symbol: str) -> SIUnit:
    """Look up a canonical metrology SIUnit by symbol (case-insensitive)."""
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("Unit symbol must be a non-empty string.")
    key = symbol.strip().upper()
    if key not in UNIT_REGISTRY:
        raise ValueError(f"Unknown metrology unit symbol: {symbol!r}.")
    return UNIT_REGISTRY[key]


def validate_physical_balance(lhs_unit: SIUnit, rhs_unit: SIUnit, context: str = "") -> bool:
    """Validate that LHS and RHS physical expressions share identical SI dimensions."""
    assert_unit(lhs_unit, rhs_unit, label=context or "physical_balance")
    return True


def validate_mass_balance(
    volume_unit: SIUnit,
    density_unit: SIUnit,
    mass_unit: SIUnit | None = None,
) -> SIUnit:
    """Validate volume * density dimensional consistency and optional target mass unit."""
    product = volume_unit * density_unit
    expected_mass = mass_unit if mass_unit is not None else KG
    assert_unit(product, expected_mass, label="mass_balance")
    return product


def validate_energy_balance(
    volume_unit: SIUnit,
    heating_value_unit: SIUnit,
    energy_unit: SIUnit | None = None,
) -> SIUnit:
    """Validate volume * heating_value energy balance dimensions."""
    product = volume_unit * heating_value_unit
    expected_energy = energy_unit if energy_unit is not None else MMBTU
    assert_unit(product, expected_energy, label="energy_balance")
    return product


def validate_volume_balance(
    flow_rate_unit: SIUnit,
    duration_unit: SIUnit,
    expected_volume_unit: SIUnit = BBL,
) -> SIUnit:
    """Validate flow_rate * duration volumetric balance dimensions."""
    product = flow_rate_unit * duration_unit
    assert_unit(product, expected_volume_unit, label="volume_balance")
    return product


def validate_unit_sequence_homogeneity(units: Sequence[SIUnit]) -> SIUnit:
    """Verify every unit in a non-empty sequence shares identical SI dimensions."""
    if not units:
        raise ValueError("Unit sequence cannot be empty.")
    base = units[0]
    assert_unit(base, base, label="sequence[0]")
    for idx, unit in enumerate(units[1:], start=1):
        assert_unit(unit, base, label=f"sequence[{idx}]")
    return base


__all__ = [
    "BBL",
    "DIMENSIONLESS",
    "KG",
    "KG_M3",
    "MAX_TICK_ABS",
    "MCF",
    "METER",
    "MMBTU",
    "PLANCK_TIME_S",
    "PSIA",
    "PSIG",
    "RANKINE",
    "SECOND",
    "UNIT_REGISTRY",
    "QFraction",
    "SIUnit",
    "assert_unit",
    "get_unit",
    "validate_energy_balance",
    "validate_mass_balance",
    "validate_physical_balance",
    "validate_unit_sequence_homogeneity",
    "validate_volume_balance",
]
