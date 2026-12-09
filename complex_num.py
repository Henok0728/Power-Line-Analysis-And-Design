from __future__ import annotations

import cmath
import math
from typing import Union

NumberLike = Union["vectors", int, float, complex]


def _is_real_number(value: object) -> bool:
    """Return True if value is a real numeric type (int or float, excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_real(value: object, name: str) -> float:
    """Validate that value is a real number and return it as a float."""
    if not _is_real_number(value):
        raise TypeError(f"{name} must be a real number (int or float), got {type(value).__name__}.")
    return float(value)


def _coerce_complex(value: object) -> complex | None:
    """Convert a vectors instance or numeric scalar into a built-in complex, or None."""
    if isinstance(value, vectors):
        return value._value
    if isinstance(value, (int, float, complex)) and not isinstance(value, bool):
        return complex(value)
    return None


def _clean_zero(value: float) -> float:
    """Normalize negative zero (-0.0) to positive zero (0.0)."""
    return 0.0 if value == 0.0 else value


def _clean_complex(value: complex) -> complex:
    """Normalize -0.0 components in a complex number to +0.0."""
    return complex(_clean_zero(value.real), _clean_zero(value.imag))


class vectors:
    """Complex number / phasor object supporting polar and rectangular operations.

    By default, polar angles are expressed in degrees, matching standard power
    systems engineering conventions.
    """

    __slots__ = ("_value",)

    def __init__(
        self,
        magnitude: float | complex = 0.0,
        angle: float = 0.0,
        degrees: bool = True,
    ) -> None:
        """Initialize a complex number from polar coordinates (magnitude, angle) or a complex value.

        Args:
            magnitude: Polar magnitude (or a built-in complex number when angle is omitted).
            angle: Polar phase angle (in degrees by default, or radians if degrees=False).
            degrees: Whether angle is given in degrees (True) or radians (False).
        """
        if isinstance(magnitude, complex):
            if angle != 0.0:
                raise TypeError("Cannot specify 'angle' when initializing from a complex number.")
            self._value = _clean_complex(magnitude)
            return

        mag = _validate_real(magnitude, "magnitude")
        ang = _validate_real(angle, "angle")
        rad = math.radians(ang) if degrees else ang
        self._value = _clean_complex(cmath.rect(mag, rad))

    @classmethod
    def from_polar(cls, magnitude: float, angle: float = 0.0, degrees: bool = True) -> vectors:
        """Construct a vectors object from polar coordinates (magnitude, angle)."""
        return cls(magnitude=magnitude, angle=angle, degrees=degrees)

    @classmethod
    def from_rectangular(cls, real: float, imag: float = 0.0) -> vectors:
        """Construct a vectors object from rectangular coordinates (real + j*imag)."""
        re = _validate_real(real, "real")
        im = _validate_real(imag, "imag")
        return cls.from_complex(complex(re, im))

    @classmethod
    def from_complex(cls, value: NumberLike) -> vectors:
        """Construct a vectors object from a built-in complex, real scalar, or vectors instance."""
        coerced = _coerce_complex(value)
        if coerced is None:
            raise TypeError(f"Cannot create vectors from {type(value).__name__}.")
        instance = cls.__new__(cls)
        instance._value = _clean_complex(coerced)
        return instance

    @property
    def real(self) -> float:
        """Real (in-phase) component."""
        return self._value.real

    @property
    def imag(self) -> float:
        """Imaginary (quadrature) component."""
        return self._value.imag

    @property
    def magnitude(self) -> float:
        """Modulus / magnitude |z|."""
        return abs(self._value)

    @property
    def angle(self) -> float:
        """Phase angle in degrees within (-180, 180]."""
        return math.degrees(cmath.phase(self._value))

    @property
    def angle_rad(self) -> float:
        """Phase angle in radians within (-pi, pi]."""
        return cmath.phase(self._value)

    def to_complex(self) -> complex:
        """Return the equivalent built-in Python complex number."""
        return self._value

    def to_rectangular(self) -> tuple[float, float]:
        """Return rectangular coordinates as (real, imag)."""
        return (self._value.real, self._value.imag)

    def to_polar(self, degrees: bool = True) -> tuple[float, float]:
        """Return polar coordinates as (magnitude, angle)."""
        mag, rad = cmath.polar(self._value)
        return (mag, math.degrees(rad) if degrees else rad)

    def copy(self) -> vectors:
        """Return a shallow copy of this vectors instance."""
        return vectors.from_complex(self._value)

    def conjugate(self) -> vectors:
        """Return the complex conjugate (a - jb)."""
        return vectors.from_complex(self._value.conjugate())

    def normalize(self) -> vectors:
        """Return a unit-magnitude vector in the same direction."""
        mag = self.magnitude
        if mag == 0.0:
            raise ValueError("Cannot normalize a zero vector.")
        return vectors.from_complex(self._value / mag)

    def rotate(self, angle: float, degrees: bool = True) -> vectors:
        """Return a new vector rotated counter-clockwise by the given angle."""
        ang = _validate_real(angle, "angle")
        rad = math.radians(ang) if degrees else ang
        return vectors.from_complex(self._value * cmath.rect(1.0, rad))

    def dot(self, other: NumberLike) -> float:
        """Compute the 2D Euclidean dot product (x1*x2 + y1*y2)."""
        other_z = _coerce_complex(other)
        if other_z is None:
            raise TypeError(f"Unsupported operand type for dot(): {type(other).__name__}.")
        return self._value.real * other_z.real + self._value.imag * other_z.imag

    def cross(self, other: NumberLike) -> float:
        """Compute the 2D cross product z-component (x1*y2 - y1*x2)."""
        other_z = _coerce_complex(other)
        if other_z is None:
            raise TypeError(f"Unsupported operand type for cross(): {type(other).__name__}.")
        return self._value.real * other_z.imag - self._value.imag * other_z.real

    def distance(self, other: NumberLike) -> float:
        """Compute the Euclidean distance |self - other|."""
        other_z = _coerce_complex(other)
        if other_z is None:
            raise TypeError(f"Unsupported operand type for distance(): {type(other).__name__}.")
        return abs(self._value - other_z)

    def roots(self, n: int) -> list[vectors]:
        """Return all n-th complex roots of this number using De Moivre's theorem."""
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError("n must be a positive integer.")
        mag, rad = cmath.polar(self._value)
        root_mag = mag ** (1.0 / n)
        return [
            vectors.from_complex(cmath.rect(root_mag, (rad + 2.0 * math.pi * k) / n))
            for k in range(n)
        ]

    def exp(self) -> vectors:
        """Return the complex exponential e^z."""
        return vectors.from_complex(cmath.exp(self._value))

    def log(self) -> vectors:
        """Return the principal natural logarithm ln(z)."""
        return vectors.from_complex(cmath.log(self._value))

    def is_close(
        self,
        other: NumberLike,
        rel_tol: float = 1e-9,
        abs_tol: float = 1e-12,
    ) -> bool:
        """Return True if this complex number is close to other within tolerances."""
        other_z = _coerce_complex(other)
        if other_z is None:
            return False
        return cmath.isclose(self._value, other_z, rel_tol=rel_tol, abs_tol=abs_tol)

    def format_polar(self, precision: int = 4) -> str:
        """Format in engineering polar notation 'magnitude ∠ angle'.""" 
        mag = _clean_zero(self.magnitude)
        ang = _clean_zero(self.angle)
        return f"{mag:.{precision}f} ∠ {ang:.{precision}f}°"

    def format_rectangular(self, precision: int = 4) -> str:
        """Format in engineering rectangular notation 'a + jb' or 'a - jb'."""
        re = _clean_zero(self._value.real)
        im = _clean_zero(self._value.imag)
        sign = "+" if im >= 0.0 else "-"
        return f"{re:.{precision}f} {sign} j{abs(im):.{precision}f}"

    def __add__(self, other: NumberLike) -> vectors:
        other_z = _coerce_complex(other)
        if other_z is None:
            return NotImplemented
        return vectors.from_complex(self._value + other_z)

    def __radd__(self, other: NumberLike) -> vectors:
        return self.__add__(other)

    def __sub__(self, other: NumberLike) -> vectors:
        other_z = _coerce_complex(other)
        if other_z is None:
            return NotImplemented
        return vectors.from_complex(self._value - other_z)

    def __rsub__(self, other: NumberLike) -> vectors:
        other_z = _coerce_complex(other)
        if other_z is None:
            return NotImplemented
        return vectors.from_complex(other_z - self._value)

    def __mul__(self, other: NumberLike) -> vectors:
        other_z = _coerce_complex(other)
        if other_z is None:
            return NotImplemented
        return vectors.from_complex(self._value * other_z)

    def __rmul__(self, other: NumberLike) -> vectors:
        return self.__mul__(other)

    def __truediv__(self, other: NumberLike) -> vectors:
        other_z = _coerce_complex(other)
        if other_z is None:
            return NotImplemented
        return vectors.from_complex(self._value / other_z)

    def __rtruediv__(self, other: NumberLike) -> vectors:
        other_z = _coerce_complex(other)
        if other_z is None:
            return NotImplemented
        return vectors.from_complex(other_z / self._value)

    def __pow__(self, other: NumberLike) -> vectors:
        other_z = _coerce_complex(other)
        if other_z is None:
            return NotImplemented
        return vectors.from_complex(self._value ** other_z)

    def __rpow__(self, other: NumberLike) -> vectors:
        other_z = _coerce_complex(other)
        if other_z is None:
            return NotImplemented
        return vectors.from_complex(other_z ** self._value)

    def __pos__(self) -> vectors:
        return self.copy()

    def __neg__(self) -> vectors:
        return vectors.from_complex(-self._value)

    def __abs__(self) -> float:
        return abs(self._value)

    def __complex__(self) -> complex:
        return self._value

    def __bool__(self) -> bool:
        return bool(self._value)

    def __eq__(self, other: object) -> bool:
        other_z = _coerce_complex(other)
        if other_z is None:
            return NotImplemented
        return self._value == other_z

    def __hash__(self) -> int:
        return hash(self._value)

    def __repr__(self) -> str:
        return f"vectors(magnitude={self.magnitude!r}, angle={self.angle!r})"

    def __str__(self) -> str:
        return self.format_polar()


ComplexNumber = vectors
Phasor = vectors

__all__ = ["vectors", "ComplexNumber", "Phasor"]
