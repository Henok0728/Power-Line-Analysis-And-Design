import cmath
import numpy as np


class TransmissionLine:
    """Unified two-port ABCD transmission line model backed by a 2x2 NumPy matrix."""

    _VALID_MODELS = {"short", "medium", "long", "exact"}

    def __init__(
        self,
        distance: float,
        z_per_km: complex,
        y_per_km: complex = 0j,
        model: str = "auto",
    ) -> None:
        if distance <= 0:
            raise ValueError(f"distance must be positive, got {distance}")
        self.distance = float(distance)
        self.z_per_km = complex(z_per_km)
        self.y_per_km = complex(y_per_km)
        self.model = self._resolve_model(self.distance, model)
        self.abcd: np.ndarray = self._build_abcd()

    @classmethod
    def from_array(
        cls,
        params: np.ndarray,
        model: str = "auto",
    ) -> "TransmissionLine | list[TransmissionLine]":
        """Create TransmissionLine(s) from [distance, z(, y)] or an (N, 2/3) NumPy matrix."""
        arr = np.asarray(params)
        if arr.ndim == 1:
            if arr.shape[0] not in (2, 3):
                raise ValueError("1D params must be [distance, z] or [distance, z, y]")
            distance_val = complex(arr[0])
            if distance_val.imag != 0:
                raise ValueError(f"distance must be real, got {arr[0]}")
            y = arr[2] if arr.shape[0] == 3 else 0j
            return cls(distance_val.real, complex(arr[1]), complex(y), model=model)
        if arr.ndim == 2 and arr.shape[1] in (2, 3):
            return [cls.from_array(row, model=model) for row in arr]
        raise ValueError(f"Expected shape (2,), (3,), (N, 2), or (N, 3), got {arr.shape}")

    @staticmethod
    def _resolve_model(distance: float, model: str) -> str:
        if model != "auto":
            if model not in TransmissionLine._VALID_MODELS:
                raise ValueError(f"Unknown model: {model!r}")
            return model
        if distance < 80:
            return "short"
        if distance < 240:
            return "medium"
        return "long"

    def _build_abcd(self) -> np.ndarray:
        z_total = self.z_per_km * self.distance
        y_total = self.y_per_km * self.distance

        if self.model == "short":
            a, b, c, d = 1.0 + 0j, z_total, 0j, 1.0 + 0j
        elif self.model == "medium":
            zy = z_total * y_total
            a = 1.0 + zy / 2.0
            b = z_total
            c = y_total * (1.0 + zy / 4.0)
            d = a
        else:  # "long" or "exact"
            if self.y_per_km == 0:
                a, b, c, d = 1.0 + 0j, z_total, 0j, 1.0 + 0j
            else:
                gamma_l = cmath.sqrt(self.z_per_km * self.y_per_km) * self.distance
                zc = cmath.sqrt(self.z_per_km / self.y_per_km)
                a = cmath.cosh(gamma_l)
                b = zc * cmath.sinh(gamma_l)
                c = cmath.sinh(gamma_l) / zc
                d = a

        return np.array([[a, b], [c, d]], dtype=np.complex128)

    @staticmethod
    def _as_vi_array(vi: np.ndarray) -> np.ndarray:
        arr = np.asarray(vi, dtype=np.complex128)
        if arr.ndim not in (1, 2) or arr.shape[0] != 2:
            raise ValueError(f"Expected [V, I] shape (2,) or (2, N), got {arr.shape}")
        return arr

    def parameters(self) -> np.ndarray:
        """Return the 2x2 ABCD parameter matrix."""
        return self.abcd

    def sending_end(self, receiving_vi: np.ndarray) -> np.ndarray:
        """Compute [V_s, I_s] from a (2,) or (2, N) receiving-end NumPy array."""
        return self.abcd @ self._as_vi_array(receiving_vi)

    def receiving_end(self, sending_vi: np.ndarray) -> np.ndarray:
        """Compute [V_r, I_r] from a (2,) or (2, N) sending-end NumPy array."""
        return np.linalg.solve(self.abcd, self._as_vi_array(sending_vi))

    def _receiving_voltage(self, sending_voltage: complex, load_current: complex) -> complex:
        a, b = self.abcd[0, 0], self.abcd[0, 1]
        return (sending_voltage - b * load_current) / a

    def voltage_regulation(self, sending_voltage: complex, load_current: complex) -> float:
        """Percentage voltage regulation using ABCD parameters."""
        a = self.abcd[0, 0]
        vr = self._receiving_voltage(sending_voltage, load_current)
        if abs(vr) == 0:
            raise ValueError("Receiving-end voltage magnitude cannot be zero.")
        vr_no_load = abs(sending_voltage) / abs(a)
        return round(((vr_no_load - abs(vr)) / abs(vr)) * 100.0, 4)

    def efficiency(
        self,
        sending_voltage: complex,
        load_current: complex,
        load_power: float,
    ) -> float:
        """Percentage transmission efficiency from sending-end complex power."""
        c, d = self.abcd[1, 0], self.abcd[1, 1]
        vr = self._receiving_voltage(sending_voltage, load_current)
        is_ = c * vr + d * load_current
        sending_power = (complex(sending_voltage) * complex(is_).conjugate()).real
        if sending_power == 0:
            raise ValueError("Sending power must be non-zero to compute efficiency.")
        return round((load_power / sending_power) * 100.0, 4)
