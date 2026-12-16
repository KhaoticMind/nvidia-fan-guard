# nvidia-fan-guard

A lightweight, **zero-dependency Linux daemon** for NVIDIA GPUs that replaces sluggish or broken automatic fan control with a **fast-response fan curve**, **TDP-scaled power feed-forward**, and a **2-stage thermal safety net (power cap + emergency clock cap)** — built directly on **NVML** (`libnvidia-ml.so.1`) via Python `ctypes` and `systemd`.

No X11, no `Coolbits`, no GUI, no third-party Python packages, and no GPU-specific hardcoded Watt or MHz limits. Works identically on **headless servers, Wayland, and X11**, and across single- or multi-GPU rigs.

---

## The Problem It Solves

Modern AI/LLM and compute workloads on Linux — especially **long-context LLM prompt prefill** (`llama.cpp`, `vLLM`, `Basalt`, `Ollama`, diffusion, CUDA rendering) — jump a GPU from **10 W idle to 100% TDP in a fraction of a second**, and multi-minute agentic loops can saturate case airflow.

On several Linux NVIDIA driver / VBIOS combinations (frequently reported on **RTX 50-series / Blackwell** cards running NVIDIA Open Kernel Modules, and on GPUs with **Zero-RPM** or slow hardware fan-slew limiters):

1. The automatic fan curve reacts too slowly (or fails to ramp properly under load).
2. Die and hotspot temperatures spike faster than the fans can spin up.
3. The GPU hits `HW Thermal Slowdown` and then triggers an emergency hardware thermal shutdown, which the Linux kernel reports as:
   ```text
   NVRM: Xid (PCI:...): 79, GPU has fallen off the bus.
   NVRM: Xid (PCI:...): 154, GPU recovery action changed from 0x0 (None) to 0x2 (OS Reboot)
   ```
   freezing the desktop or dropping the GPU until a reboot.

---

## How `nvidia-fan-guard` Works

Instead of waiting for the GPU to already be overheating before spinning up the fans, `nvidia-fan-guard` combines three control-engineering layers:

1. **Power Feed-Forward (Proactive Ramp by % of TDP)**
   - Temperature is a *delayed effect*; electrical power draw is the *instantaneous cause*.
   - The daemon auto-discovers each GPU's default TDP via NVML and tracks an exponential moving average (EMA, default `1.0 s`) of `power_draw / default_tdp`.
   - When sustained load crosses your configured TDP ratio (e.g. `65%` → `70%` fan, `85%` → `100%` fan), the fans start accelerating **immediately** — beating hardware fan-slew inertia by several seconds, regardless of whether the card is a 115 W, 180 W, 350 W, or 575 W GPU.
   - At idle or light desktop/video loads (`< 45%` TDP), feed-forward stays inactive and only the quiet temperature curve governs fan speed.

2. **Asymmetric Temperature Fan Curve**
   - Linearly interpolated temperature-to-fan curve (`fan_target = max(temp_curve, power_feedforward)`).
   - **Ramps UP immediately** on every `0.5 s` poll.
   - **Ramps DOWN smoothly** (e.g. `6%/s`) only after a configurable hold period (`4.0 s`), preventing annoying acoustic "sawtooth" cycling between requests.
   - Keeping a quiet non-zero idle floor (e.g. `40–45%`) eliminates Zero-RPM startup delay.

3. **2-Stage Thermal Safety Net (with Anti-Ping-Pong Hold Time)**
   - Many NVIDIA GPUs do not expose editable VBIOS thermal targets on Linux and enforce a high minimum power limit (e.g. `150 W` floor on a `180 W` card), which may still overheat once case air saturates during continuous multi-minute workloads.
   - **Stage 1 (`on_temp_c`):** lowers the GPU's NVML power limit (e.g. to `83%` of default TDP, clamped to the card's legal range).
   - **Stage 2 (`emergency_temp_c`):** if temperature still climbs even at the minimum VBIOS power limit, forces fans to `100%` and temporarily caps the max graphics clock via NVML (`nvmlDeviceSetGpuLockedClocks`, default `70%` of the card's max boost clock). Because power scales with $V^2 \cdot f$, this drops real power draw well below the VBIOS power-limit floor and stops thermal runaway immediately.
   - **Anti-ping-pong hold (`throttle_hold_seconds`, default `15 s`):** prevents brief sub-second dips between compute chunks from prematurely restoring full power before the heatsink has actually cooled below `off_temp_c` continuously.

4. **Fail-Safe Shutdown**
   - On `SIGTERM` / `SIGINT` (`systemctl stop`), the daemon cleanly restores **automatic GPU fan control** (`nvmlDeviceSetDefaultFanSpeed_v2`), the **default power limit**, and **unlocked GPU clocks** on every managed GPU.

---

## Real-World Impact (Example: 179k-Token LLM Prefill)

Measured at 10 Hz via NVML during a continuous 179k-token cold prompt prefill at full 180 W TDP inside a closed case (~30 °C ambient):

| Control Mode | Outcome | Peak Temp | Thermal Throttling |
|---|---|---:|---|
| Default Linux driver auto fan | **Crash (`Xid 79` in 4–9 s)** | >79 °C → bus drop | `HW Thermal Slowdown` → shutdown |
| `nvidia-fan-guard` (temp curve only) | Passed (21.5 s) | 82 °C | Soft-throttle triggered once (`180 W → 150 W`) |
| `nvidia-fan-guard` (**with power feed-forward**) | **Passed (21.6 s, full 180 W)** | **76–79 °C steady** *(81 °C brief spike)* | **None (`0x400` on every sample)** |

---

## Requirements

- Linux with `systemd`
- NVIDIA Linux driver providing `libnvidia-ml.so.1` (NVML, R520+ for `nvmlDeviceSetFanSpeed_v2`)
- Python 3.8+ (standard library only — **zero pip packages**)
- Root privileges (required by NVML to set fan speeds, power limits, and locked clocks)

---

## Quick Installation

```bash
git clone https://github.com/KhaoticMind/nvidia-fan-guard.git
cd nvidia-fan-guard
sudo ./install.sh
```

Check status and startup auto-discovery logs:

```bash
sudo journalctl -u nvidia-fan-guard -n 20 --no-pager
nvidia-smi --query-gpu=fan.speed,temperature.gpu,power.draw,power.limit --format=csv
```

Example startup log:

```text
[nvidia-fan-guard] managing GPU 0 (NVIDIA GeForce RTX 5060 Ti): fans=2, TDP=180W, feedforward=on, guard[s1=77C->150W, s2=80C->2163MHz, off=70C, hold=15s]
```

---

## Configuration

All parameters live in `/etc/nvidia-fan-guard.conf` (no need to edit the Python code):

```ini
[general]
# "all" or comma-separated GPU indices (e.g. "0" or "0,1")
gpus = all
poll_seconds = 0.5

[fan_curve]
# Comma-separated "temp_c:fan_pct" points (linearly interpolated)
points = 45:45, 52:60, 60:75, 68:88, 74:100
ramp_down_hold_seconds = 4.0
ramp_down_pct_per_second = 6.0

[power_feedforward]
# Proactive ramp based on power_ema / default_tdp
enabled = true
ema_seconds = 1.0
points = 0.45:0, 0.65:70, 0.85:100

[clocks]
# Optional steady-state max graphics clock cap ("off", boost ratio like "0.84", or MHz like "2600")
max_clock = off

[thermal_guard]
# 2-stage thermal safety net:
#   Stage 1 (on_temp_c): lowers power limit to throttle_power_ratio of default TDP
#   Stage 2 (emergency_temp_c): caps max graphics clock to emergency_clock_ratio of max clock
# "auto" derives margins from each GPU's VBIOS slowdown threshold (on = slowdown - 11C, emergency = on + 3C, off = on - 7C)
enabled = true
on_temp_c = auto
emergency_temp_c = auto
off_temp_c = auto
throttle_hold_seconds = 15.0
throttle_power_ratio = 0.83
emergency_clock_ratio = 0.70
```

After editing `/etc/nvidia-fan-guard.conf`, apply changes with:

```bash
sudo systemctl restart nvidia-fan-guard
```

### Tuning Tips
- **Quieter idle / cooler climate:** lower the idle floor (e.g. `45:35` or `40:30`) and shift the temperature points right.
- **Hotter ambient / sustained multi-minute AI loops:** set explicit conservative thermal guard thresholds (e.g. `on_temp_c = 77`, `emergency_temp_c = 80`, `off_temp_c = 70`, `throttle_hold_seconds = 15.0`).
- **Taming V/F boost spikes on Blackwell / RTX 50-series:** set `max_clock = 0.84` (or an explicit MHz cap like `2600`) under `[clocks]` to prevent sudden boost-voltage excursions during idle/decode → prefill transitions without locking idle clocks high. Stage 2 restores back to `max_clock` after cooling, and stopping the service unlocks clocks cleanly.
- **Disable thermal guard (fan curve + feed-forward only):** set `enabled = false` under `[thermal_guard]`.

---

## Manual / Standalone Usage

You can test the script directly in the foreground before enabling the service:

```bash
sudo python3 /usr/local/sbin/nvidia-fan-guard.py --config /etc/nvidia-fan-guard.conf
```

Press `Ctrl+C` at any time — the script immediately restores automatic GPU fan control, default power limits, and unlocked clocks.

---

## Uninstall

```bash
sudo ./uninstall.sh
```

This disables and removes `nvidia-fan-guard.service` and `/usr/local/sbin/nvidia-fan-guard.py`, restoring native GPU fan control. (`/etc/nvidia-fan-guard.conf` is kept in case you reinstall later.)

---

## Repository Contents

- `nvidia-fan-guard.py` — main NVML daemon (pure Python 3 standard library)
- `nvidia-fan-guard.conf` — hardware-agnostic INI configuration template
- `nvidia-fan-guard.service` — `systemd` unit with automatic restart
- `install.sh` / `uninstall.sh` — clean root installer and uninstaller
- `LICENSE` — MIT License

---

## License

MIT — see [LICENSE](LICENSE).
