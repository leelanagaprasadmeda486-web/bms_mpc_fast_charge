import numpy as np
from dataclasses import dataclass

@dataclass
class CellParams:
    Q_nom: float = 3.0 * 3600.0   # Nominal capacity in Coulombs (3 Ah)
    eta: float = 0.995            # Coulombic efficiency
    R0: float = 0.035             # Ohmic resistance (Ohms)
    R1: float = 0.025             # Polarization resistance (Ohms)
    C1: float = 1200.0            # Polarization capacitance (Farads)
    C_th: float = 45.0            # Thermal capacitance (J/K)
    R_th: float = 15.0            # Thermal resistance to ambient (K/W)
    T_amb: float = 25.0           # Ambient temperature (deg C)
    V_max: float = 4.20           # Max terminal voltage (V)
    T_max: float = 45.0           # Max safe temperature (deg C)
    I_max: float = 9.0            # Max charge current (3C for 3 Ah cell)


class ElectroThermalCell:
    def __init__(self, params: CellParams, z0: float = 0.1, T0: float = 25.0):
        self.p = params
        self.z = z0
        self.v1 = 0.0
        self.T = T0

    @staticmethod
    def ocv(z: float) -> float:
        """Smooth analytical OCV-SoC curve for a typical NMC Li-ion cell (3.0V - 4.2V)."""
        z_clipped = np.clip(z, 0.0, 1.0)
        return (
            3.0
            + 1.2 * z_clipped
            - 0.15 * np.exp(-15.0 * z_clipped)
            + 0.08 * np.exp(-20.0 * (1.0 - z_clipped))
        )

    def terminal_voltage(self, I: float) -> float:
        return self.ocv(self.z) + self.v1 + I * self.p.R0

    def step(self, I: float, dt: float = 1.0) -> dict:
        """Advance cell state by dt seconds under charging current I (A)."""
        p = self.p
        alpha = np.exp(-dt / (p.R1 * p.C1))

        # 1. Electrical states
        z_next = np.clip(self.z + (p.eta * dt / p.Q_nom) * I, 0.0, 1.0)
        v1_next = alpha * self.v1 + p.R1 * (1.0 - alpha) * I

        # 2. Thermal state (Joule heating + convective cooling)
        q_gen = (I ** 2) * p.R0 + (self.v1 ** 2) / p.R1
        q_cool = (self.T - p.T_amb) / p.R_th
        T_next = self.T + (dt / p.C_th) * (q_gen - q_cool)

        # Update internal states
        self.z, self.v1, self.T = z_next, v1_next, T_next
        vt = self.terminal_voltage(I)

        return {"soc": self.z, "v1": self.v1, "temp": self.T, "voltage": vt, "current": I}