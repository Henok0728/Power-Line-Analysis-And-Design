# Transmission Line System Analysis & Design

![Transmission Line System](assets/images.jpg)

> Analysis of power transmission line parameters—ABCD two-port matrices, voltage regulation, and transmission efficiency—modeled with unified NumPy matrix operations in Python.

**Developer:** Henok Gizaw Nigatu

---

## Overview

Any balanced sinusoidal transmission line can be represented as a linear two-port network relating sending-end phasors $(V_S, I_S)$ and receiving-end phasors $(V_R, I_R)$:

$$
\begin{bmatrix}
V_S \\
I_S
\end{bmatrix}
=
\begin{bmatrix}
A & B \\
C & D
\end{bmatrix}
\begin{bmatrix}
V_R \\
I_R
\end{bmatrix}
$$

Using the inverse transformation (solved via `np.linalg.solve`), the receiving-end quantities can be recovered directly from the sending-end state vector:

$$
\begin{bmatrix}
V_R \\
I_R
\end{bmatrix}
=
\begin{bmatrix}
A & B \\
C & D
\end{bmatrix}^{-1}
\begin{bmatrix}
V_S \\
I_S
\end{bmatrix}
$$

For all symmetric passive transmission lines, the reciprocity identity holds:

$$
AD - BC = 1 \quad \Longleftrightarrow \quad \det(\mathbf{ABCD}) = 1
$$

---

## Mathematical Models

Given line length $d$ ($\text{km}$), per-unit-length series impedance $z$ ($\Omega/\text{km}$), and per-unit-length shunt admittance $y$ ($\text{S}/\text{km}$), the total lumped parameters are:

$$
Z = z \cdot d, \qquad Y = y \cdot d
$$

`TransmissionLine` automatically selects the model from $d$ (`model="auto"`), or allows forcing `"short"`, `"medium"`, `"long"`, or `"exact"`.

### 1. Short Transmission Line ($d < 80\text{ km}$)
Shunt admittance is neglected ($Y \approx 0$):

$$
\mathbf{ABCD}_{\text{short}} =
\begin{bmatrix}
1 & Z \\
0 & 1
\end{bmatrix}
$$

### 2. Medium Transmission Line — Nominal-$\pi$ ($80\text{ km} \le d < 240\text{ km}$)
Shunt admittance is split equally at both ends of the line:

$$
\mathbf{ABCD}_{\text{medium}} =
\begin{bmatrix}
1 + \dfrac{ZY}{2} & Z \\[8pt]
Y\left(1 + \dfrac{ZY}{4}\right) & 1 + \dfrac{ZY}{2}
\end{bmatrix}
$$

### 3. Long / Exact Transmission Line ($d \ge 240\text{ km}$ or `model="exact"`)
Distributed parameters are modeled with the propagation constant $\gamma$ and characteristic impedance $Z_c$:

$$
\gamma = \sqrt{z y}, \qquad Z_c = \sqrt{\frac{z}{y}}
$$

$$
\mathbf{ABCD}_{\text{long}} =
\begin{bmatrix}
\cosh(\gamma d) & Z_c \sinh(\gamma d) \\[6pt]
\dfrac{1}{Z_c} \sinh(\gamma d) & \cosh(\gamma d)
\end{bmatrix}
$$

*(When $y = 0$, the model cleanly reduces to the lossless/short-line matrix $\begin{bmatrix} 1 & Z \\ 0 & 1 \end{bmatrix}$.)*

---

## Performance Analysis Equations

Given sending-end voltage $V_S$, load current $I_L$, and active load power $P_{\text{load}}$:

1. **Receiving-End Voltage:**

$$
V_R = \frac{V_S - B I_L}{A}
$$

2. **Voltage Regulation ($\text{VR \%}$):**
   At no load ($I_L = 0$), the receiving-end voltage magnitude is $|V_{R,\text{nl}}| = \frac{|V_S|}{|A|}$, giving:

$$
\text{VR (\%)} = \frac{\dfrac{|V_S|}{|A|} - |V_R|}{|V_R|} \times 100
$$

3. **Sending-End Current & Active Power:**

$$
I_S = C V_R + D I_L, \qquad P_S = \operatorname{Re}\!\left(V_S I_S^{*}\right)
$$

4. **Transmission Efficiency ($\eta\text{ \%}$):**

$$
\eta\text{ (\%)} = \frac{P_{\text{load}}}{P_S} \times 100
$$

---

## Project Structure

- `src/performance_analysis.py` — Unified `TransmissionLine` class (`__init__`, `from_array`, `parameters`, `sending_end`, `receiving_end`, `voltage_regulation`, `efficiency`).
- `src/main.py` — Example script demonstrating single-line analysis, `(2, N)` vectorized `[V, I]` calculations, and `(N, 3)` batch matrix construction.

## Usage

### Requirements
- Python 3.10+
- `numpy`

### Run the Example

```bash
python3 src/main.py
```

### Quick API Example

```python
import numpy as np
from src.performance_analysis import TransmissionLine

# Single line from named per-km parameters
line = TransmissionLine(distance=120, z_per_km=0.1 + 0.4j, y_per_km=3e-6j)
abcd = line.parameters()

# Vectorized [V, I] computation for multiple operating points (2 x N)
receiving_vi = np.array([[132_000 + 0j, 132_000 + 0j], [200 - 50j, 300 - 80j]])
sending_vi = line.sending_end(receiving_vi)

# Batch construction from an (N, 3) matrix: [distance, z_per_km, y_per_km]
lines = TransmissionLine.from_array(
    np.array([
        [50, 0.1 + 0.35j, 0j],
        [150, 0.08 + 0.40j, 2.8e-6j],
        [300, 0.05 + 0.42j, 3.2e-6j],
    ])
)
```
