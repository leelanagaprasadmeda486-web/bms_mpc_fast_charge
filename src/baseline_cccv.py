import os
import numpy as np
import matplotlib.pyplot as plt
from src.cell_model import ElectroThermalCell, CellParams


def run_cccv_simulation(
    z_start: float = 0.10,
    z_target: float = 0.80,
    dt: float = 1.0,
    max_time_s: int = 3600,
):
    params = CellParams()
    cell = ElectroThermalCell(params, z0=z_start, T0=params.T_amb)

    history = {
        "time_min": [],
        "soc": [],
        "voltage": [],
        "current": [],
        "temp": [],
    }

    for step in range(max_time_s):
        # Compute max current that keeps terminal voltage <= V_max
        i_cv = (params.V_max - cell.ocv(cell.z) - cell.v1) / params.R0
        i_cmd = float(np.clip(i_cv, 0.0, params.I_max))

        state = cell.step(I=i_cmd, dt=dt)

        history["time_min"].append((step + 1) * dt / 60.0)
        history["soc"].append(state["soc"] * 100.0)
        history["voltage"].append(state["voltage"])
        history["current"].append(state["current"])
        history["temp"].append(state["temp"])

        if state["soc"] >= z_target:
            break

    return history, params


def plot_results(history: dict, params: CellParams, save_path: str):
    t = history["time_min"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    fig.suptitle("Day 1 Baseline: Standard CC-CV Fast Charging (10% to 80% SoC)", fontsize=13)

    # 1. State of Charge
    axes[0, 0].plot(t, history["soc"], color="#1f77b4", linewidth=2)
    axes[0, 0].axhline(80.0, color="gray", linestyle="--", linewidth=1, label="Target (80%)")
    axes[0, 0].set_ylabel("SoC (%)")
    axes[0, 0].set_title("State of Charge")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    # 2. Terminal Voltage
    axes[0, 1].plot(t, history["voltage"], color="#ff7f0e", linewidth=2)
    axes[0, 1].axhline(params.V_max, color="red", linestyle="--", linewidth=1, label=f"V_max ({params.V_max} V)")
    axes[0, 1].set_ylabel("Voltage (V)")
    axes[0, 1].set_title("Terminal Voltage")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # 3. Charging Current
    axes[1, 0].plot(t, history["current"], color="#2ca02c", linewidth=2)
    axes[1, 0].axhline(params.I_max, color="gray", linestyle="--", linewidth=1, label=f"I_max ({params.I_max} A)")
    axes[1, 0].set_xlabel("Time (min)")
    axes[1, 0].set_ylabel("Current (A)")
    axes[1, 0].set_title("Charging Current")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    # 4. Core Temperature
    axes[1, 1].plot(t, history["temp"], color="#d62728", linewidth=2)
    axes[1, 1].axhline(params.T_max, color="black", linestyle="--", linewidth=1, label=f"T_max ({params.T_max} °C)")
    axes[1, 1].set_xlabel("Time (min)")
    axes[1, 1].set_ylabel("Temperature (°C)")
    axes[1, 1].set_title("Core Temperature")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    hist, p = run_cccv_simulation()

    charge_time_min = hist["time_min"][-1]
    peak_temp = max(hist["temp"])
    peak_volt = max(hist["voltage"])

    print("--- Day 1 CC-CV Benchmark Results ---")
    print(f"10% -> 80% Charge Time : {charge_time_min:.2f} min")
    print(f"Peak Terminal Voltage  : {peak_volt:.3f} V (Limit: {p.V_max} V)")
    print(f"Peak Core Temperature  : {peak_temp:.2f} °C (Limit: {p.T_max} °C)")

    output_file = "results/day1_baseline_cccv.png"
    plot_results(hist, p, output_file)
    print(f"Saved plot to {output_file}")