import numpy as np
from performance_analysis import TransmissionLine


def main() -> None:
    # Example 1: Create a single line using named per-km parameters
    line = TransmissionLine(distance=120, z_per_km=0.1 + 0.4j, y_per_km=3e-6j)
    print(f"Model selected: {line.model} ({line.distance} km)")
    print("ABCD matrix:\n", line.parameters())

    # Vectorized [V, I] computation for multiple operating points (2 x N)
    receiving_vi = np.array(
        [
            [132_000 + 0j, 132_000 + 0j],
            [200 - 50j, 300 - 80j],
        ],
        dtype=np.complex128,
    )
    sending_vi = line.sending_end(receiving_vi)
    recovered_vi = line.receiving_end(sending_vi)
    print("\nSending-end [V, I] (2 x N):\n", sending_vi)
    print("Recovered receiving-end [V, I]:\n", recovered_vi)

    # Example 2: Batch creation from an (N, 3) NumPy matrix [distance, z_per_km, y_per_km]
    line_matrix = np.array(
        [
            [50, 0.1 + 0.35j, 0j],
            [150, 0.08 + 0.40j, 2.8e-6j],
            [300, 0.05 + 0.42j, 3.2e-6j],
        ],
        dtype=np.complex128,
    )
    lines = TransmissionLine.from_array(line_matrix)
    vs = 132_000 + 0j
    il = 250 - 60j
    p_load = 30e6

    print("\nBatch line analysis:")
    for item in lines:
        vr_reg = item.voltage_regulation(vs, il)
        eff = item.efficiency(vs, il, p_load)
        print(
            f"- {item.distance:5.1f} km [{item.model:6s}]: "
            f"reg={vr_reg:.4f}%, eff={eff:.4f}%, det={np.linalg.det(item.abcd):.4f}"
        )


if __name__ == "__main__":
    main()
