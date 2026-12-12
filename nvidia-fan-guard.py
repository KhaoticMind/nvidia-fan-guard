#!/usr/bin/env python3
"""
nvidia-fan-guard: Hardware-agnostic NVML fan-curve + power feed-forward + thermal soft-throttle daemon.

Features:
- Auto-discovers NVIDIA GPUs, fan counts, default/min power limits, and VBIOS thermal thresholds via NVML.
- Fast thermal response using power-based feed-forward (scaled to each GPU's own TDP, no fixed Watt constants).
- Asymmetric ramp: accelerates immediately on load/temperature rise, decelerates smoothly after a hold period.
- Thermal soft-throttle: temporarily caps power limit before VBIOS slowdown/shutdown thresholds are reached.
- Safe shutdown: restores automatic GPU fan control and default power limits on SIGTERM/SIGINT.
"""

import argparse
import configparser
import ctypes
import math
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

NVML_TEMP_GPU = 0
NVML_THRESHOLD_SLOWDOWN = 1

running = True


def _handle_signal(signum, _frame):
    global running
    running = False


def log(msg: str) -> None:
    print(f"[nvidia-fan-guard] {msg}", flush=True)


def parse_curve(spec: str, float_x: bool = False) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        x_s, y_s = item.split(":", 1)
        x = float(x_s.strip()) if float_x else float(int(x_s.strip()))
        y = float(y_s.strip())
        pts.append((x, y))
    if not pts:
        raise ValueError(f"empty curve specification: {spec!r}")
    pts.sort(key=lambda p: p[0])
    return pts


def interp_curve(val: float, curve: List[Tuple[float, float]]) -> float:
    if val <= curve[0][0]:
        return curve[0][1]
    if val >= curve[-1][0]:
        return curve[-1][1]
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x0 <= val <= x1:
            if x1 == x0:
                return y1
            ratio = (val - x0) / (x1 - x0)
            return y0 + ratio * (y1 - y0)
    return curve[-1][1]


@dataclass
class Config:
    gpus: str = "all"
    poll_seconds: float = 0.5
    temp_curve: List[Tuple[float, float]] = field(
        default_factory=lambda: [(45, 45), (52, 60), (60, 75), (68, 88), (74, 100)]
    )
    ramp_down_hold_seconds: float = 4.0
    ramp_down_pct_per_second: float = 6.0
    ff_enabled: bool = True
    ff_ema_seconds: float = 1.0
    ff_curve: List[Tuple[float, float]] = field(
        default_factory=lambda: [(0.45, 0), (0.65, 70), (0.85, 100)]
    )
    guard_enabled: bool = True
    guard_on_temp_c: Optional[int] = None   # None => auto (slowdown - 7C)
    guard_off_temp_c: Optional[int] = None  # None => auto (slowdown - 13C)
    guard_power_ratio: float = 0.83


def load_config(path: Optional[str]) -> Config:
    cfg = Config()
    if not path or not os.path.exists(path):
        return cfg

    parser = configparser.ConfigParser()
    parser.read(path, encoding="utf-8")

    if parser.has_section("general"):
        g = parser["general"]
        cfg.gpus = g.get("gpus", cfg.gpus).strip()
        cfg.poll_seconds = max(0.1, g.getfloat("poll_seconds", cfg.poll_seconds))

    if parser.has_section("fan_curve"):
        f = parser["fan_curve"]
        if "points" in f:
            cfg.temp_curve = parse_curve(f["points"], float_x=False)
        cfg.ramp_down_hold_seconds = max(0.0, f.getfloat("ramp_down_hold_seconds", cfg.ramp_down_hold_seconds))
        cfg.ramp_down_pct_per_second = max(0.5, f.getfloat("ramp_down_pct_per_second", cfg.ramp_down_pct_per_second))

    if parser.has_section("power_feedforward"):
        p = parser["power_feedforward"]
        cfg.ff_enabled = p.getboolean("enabled", cfg.ff_enabled)
        cfg.ff_ema_seconds = max(0.1, p.getfloat("ema_seconds", cfg.ff_ema_seconds))
        if "points" in p:
            cfg.ff_curve = parse_curve(p["points"], float_x=True)

    if parser.has_section("thermal_guard"):
        t = parser["thermal_guard"]
        cfg.guard_enabled = t.getboolean("enabled", cfg.guard_enabled)
        on_raw = t.get("on_temp_c", "auto").strip().lower()
        off_raw = t.get("off_temp_c", "auto").strip().lower()
        cfg.guard_on_temp_c = None if on_raw == "auto" else int(on_raw)
        cfg.guard_off_temp_c = None if off_raw == "auto" else int(off_raw)
        cfg.guard_power_ratio = min(0.99, max(0.50, t.getfloat("throttle_power_ratio", cfg.guard_power_ratio)))

    return cfg


class Nvml:
    def __init__(self):
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        self.lib = lib

        lib.nvmlInit_v2.restype = ctypes.c_int
        lib.nvmlShutdown.restype = ctypes.c_int
        lib.nvmlDeviceGetCount_v2.argtypes = [ctypes.POINTER(ctypes.c_uint)]
        lib.nvmlDeviceGetCount_v2.restype = ctypes.c_int
        lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
        lib.nvmlDeviceGetName.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
        lib.nvmlDeviceGetName.restype = ctypes.c_int
        lib.nvmlDeviceGetNumFans.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
        lib.nvmlDeviceGetNumFans.restype = ctypes.c_int
        lib.nvmlDeviceGetTemperature.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
        lib.nvmlDeviceGetTemperature.restype = ctypes.c_int
        lib.nvmlDeviceGetTemperatureThreshold.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)
        ]
        lib.nvmlDeviceGetTemperatureThreshold.restype = ctypes.c_int
        lib.nvmlDeviceGetPowerUsage.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
        lib.nvmlDeviceGetPowerUsage.restype = ctypes.c_int
        lib.nvmlDeviceSetFanSpeed_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint]
        lib.nvmlDeviceSetFanSpeed_v2.restype = ctypes.c_int
        lib.nvmlDeviceSetDefaultFanSpeed_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        lib.nvmlDeviceSetDefaultFanSpeed_v2.restype = ctypes.c_int
        lib.nvmlDeviceGetPowerManagementDefaultLimit.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
        lib.nvmlDeviceGetPowerManagementDefaultLimit.restype = ctypes.c_int
        lib.nvmlDeviceGetPowerManagementLimitConstraints.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)
        ]
        lib.nvmlDeviceGetPowerManagementLimitConstraints.restype = ctypes.c_int
        lib.nvmlDeviceSetPowerManagementLimit.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        lib.nvmlDeviceSetPowerManagementLimit.restype = ctypes.c_int

    def init(self) -> int:
        return self.lib.nvmlInit_v2()

    def shutdown(self) -> int:
        return self.lib.nvmlShutdown()


@dataclass
class GpuState:
    index: int
    handle: ctypes.c_void_p
    name: str
    num_fans: int
    default_pl_mw: int
    min_pl_mw: int
    throttle_pl_mw: int
    has_power_read: bool
    has_power_limit: bool
    on_temp_c: int
    off_temp_c: int
    applied_fan: Optional[int] = None
    last_rise_time: float = 0.0
    power_ema_mw: Optional[float] = None
    throttled: bool = False


def discover_gpus(nvml: Nvml, cfg: Config) -> List[GpuState]:
    count = ctypes.c_uint(0)
    rc = nvml.lib.nvmlDeviceGetCount_v2(ctypes.byref(count))
    if rc != 0 or count.value == 0:
        raise RuntimeError(f"no NVIDIA GPUs visible (rc={rc}, count={count.value})")

    if cfg.gpus.lower() == "all":
        indices = list(range(count.value))
    else:
        indices = [int(x.strip()) for x in cfg.gpus.split(",") if x.strip()]

    states: List[GpuState] = []
    for idx in indices:
        if idx < 0 or idx >= count.value:
            log(f"WARNING: GPU index {idx} out of range (0..{count.value - 1}), skipping")
            continue

        dev = ctypes.c_void_p()
        if nvml.lib.nvmlDeviceGetHandleByIndex_v2(idx, ctypes.byref(dev)) != 0:
            log(f"WARNING: could not open GPU {idx}, skipping")
            continue

        name_buf = ctypes.create_string_buffer(96)
        nvml.lib.nvmlDeviceGetName(dev, name_buf, len(name_buf))
        name = name_buf.value.decode("utf-8", errors="replace") or f"GPU {idx}"

        nf = ctypes.c_uint(0)
        rc_nf = nvml.lib.nvmlDeviceGetNumFans(dev, ctypes.byref(nf))
        if rc_nf != 0 or nf.value == 0:
            log(f"INFO: GPU {idx} ({name}) reports no controllable fans (rc={rc_nf}, count={nf.value}), skipping")
            continue

        def_pl = ctypes.c_uint(0)
        min_pl = ctypes.c_uint(0)
        max_pl = ctypes.c_uint(0)
        pwr_probe = ctypes.c_uint(0)

        has_power_read = (
            nvml.lib.nvmlDeviceGetPowerUsage(dev, ctypes.byref(pwr_probe)) == 0
            and nvml.lib.nvmlDeviceGetPowerManagementDefaultLimit(dev, ctypes.byref(def_pl)) == 0
            and def_pl.value > 0
        )
        has_power_limit = (
            has_power_read
            and nvml.lib.nvmlDeviceGetPowerManagementLimitConstraints(
                dev, ctypes.byref(min_pl), ctypes.byref(max_pl)
            ) == 0
            and min_pl.value < def_pl.value
        )

        throttle_pl = 0
        if has_power_limit:
            desired = int(def_pl.value * cfg.guard_power_ratio)
            throttle_pl = max(min_pl.value, min(def_pl.value, desired))

        slowdown = ctypes.c_uint(0)
        rc_sd = nvml.lib.nvmlDeviceGetTemperatureThreshold(dev, NVML_THRESHOLD_SLOWDOWN, ctypes.byref(slowdown))
        sd_val = int(slowdown.value) if (rc_sd == 0 and slowdown.value >= 70) else 89

        on_c = cfg.guard_on_temp_c if cfg.guard_on_temp_c is not None else max(70, sd_val - 7)
        off_c = cfg.guard_off_temp_c if cfg.guard_off_temp_c is not None else max(60, on_c - 6)
        if off_c >= on_c:
            off_c = on_c - 4

        states.append(
            GpuState(
                index=idx,
                handle=dev,
                name=name,
                num_fans=int(nf.value),
                default_pl_mw=int(def_pl.value),
                min_pl_mw=int(min_pl.value),
                throttle_pl_mw=throttle_pl,
                has_power_read=has_power_read,
                has_power_limit=has_power_limit,
                on_temp_c=on_c,
                off_temp_c=off_c,
            )
        )

    return states


def main() -> int:
    ap = argparse.ArgumentParser(description="Hardware-agnostic NVIDIA NVML fan curve and thermal guard")
    ap.add_argument("-c", "--config", default="/etc/nvidia-fan-guard.conf", help="Path to INI config file")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    cfg = load_config(args.config)
    nvml = Nvml()

    inited = False
    for attempt in range(15):
        if not running:
            return 0
        if nvml.init() == 0:
            inited = True
            break
        log(f"waiting for NVML (attempt {attempt + 1}/15)...")
        time.sleep(2.0)
    if not inited:
        log("ERROR: failed to initialize NVML")
        return 1

    gpus: List[GpuState] = []
    try:
        gpus = discover_gpus(nvml, cfg)
        if not gpus:
            log("ERROR: no controllable GPUs found")
            return 1

        for g in gpus:
            tdp_info = f"TDP={g.default_pl_mw // 1000}W" if g.has_power_read else "TDP=n/a"
            guard_info = (
                f"soft-throttle={g.on_temp_c}C/{g.off_temp_c}C->{g.throttle_pl_mw // 1000}W"
                if (cfg.guard_enabled and g.has_power_limit)
                else "soft-throttle=off"
            )
            ff_info = "feedforward=on" if (cfg.ff_enabled and g.has_power_read) else "feedforward=off"
            log(f"managing GPU {g.index} ({g.name}): fans={g.num_fans}, {tdp_info}, {ff_info}, {guard_info}")

        alpha = 1.0 - math.exp(-cfg.poll_seconds / cfg.ff_ema_seconds)
        max_down_step = max(1, int(round(cfg.ramp_down_pct_per_second * cfg.poll_seconds)))

        temp = ctypes.c_uint(0)
        pwr = ctypes.c_uint(0)

        while running:
            now = time.monotonic()
            for g in gpus:
                rc = nvml.lib.nvmlDeviceGetTemperature(g.handle, NVML_TEMP_GPU, ctypes.byref(temp))
                if rc != 0:
                    log(f"ERROR: GPU {g.index} temperature read failed (rc={rc}); exiting for restart")
                    return 1
                t_c = int(temp.value)

                fan_from_temp = interp_curve(t_c, cfg.temp_curve)
                fan_from_pwr = 0.0

                if cfg.ff_enabled and g.has_power_read:
                    if nvml.lib.nvmlDeviceGetPowerUsage(g.handle, ctypes.byref(pwr)) == 0:
                        p_mw = float(pwr.value)
                        if g.power_ema_mw is None:
                            g.power_ema_mw = p_mw
                        else:
                            g.power_ema_mw = alpha * p_mw + (1.0 - alpha) * g.power_ema_mw
                        tdp_ratio = g.power_ema_mw / float(g.default_pl_mw)
                        fan_from_pwr = interp_curve(tdp_ratio, cfg.ff_curve)

                want_fan = int(round(min(100.0, max(0.0, max(fan_from_temp, fan_from_pwr)))))

                if g.applied_fan is None:
                    next_fan = want_fan
                    g.last_rise_time = now
                elif want_fan > g.applied_fan:
                    next_fan = want_fan
                    g.last_rise_time = now
                elif want_fan < g.applied_fan:
                    if (now - g.last_rise_time) >= cfg.ramp_down_hold_seconds:
                        next_fan = max(want_fan, g.applied_fan - max_down_step)
                    else:
                        next_fan = g.applied_fan
                else:
                    next_fan = g.applied_fan

                if next_fan != g.applied_fan:
                    for i in range(g.num_fans):
                        rc_f = nvml.lib.nvmlDeviceSetFanSpeed_v2(g.handle, i, next_fan)
                        if rc_f != 0:
                            log(f"WARNING: GPU {g.index} fan {i} -> {next_fan}% failed (rc={rc_f})")
                    g.applied_fan = next_fan

                if cfg.guard_enabled and g.has_power_limit:
                    if not g.throttled and t_c >= g.on_temp_c:
                        if nvml.lib.nvmlDeviceSetPowerManagementLimit(g.handle, g.throttle_pl_mw) == 0:
                            g.throttled = True
                            log(
                                f"WARNING: GPU {g.index} temp={t_c}C >= {g.on_temp_c}C -> "
                                f"soft-throttle power limit to {g.throttle_pl_mw // 1000}W"
                            )
                    elif g.throttled and t_c <= g.off_temp_c:
                        if nvml.lib.nvmlDeviceSetPowerManagementLimit(g.handle, g.default_pl_mw) == 0:
                            g.throttled = False
                            log(
                                f"INFO: GPU {g.index} temp={t_c}C <= {g.off_temp_c}C -> "
                                f"restored power limit to {g.default_pl_mw // 1000}W"
                            )

            time.sleep(cfg.poll_seconds)

        return 0
    finally:
        log("stopping: restoring automatic fan control and default power limits")
        for g in gpus:
            for i in range(g.num_fans):
                nvml.lib.nvmlDeviceSetDefaultFanSpeed_v2(g.handle, i)
            if g.throttled and g.default_pl_mw > 0:
                nvml.lib.nvmlDeviceSetPowerManagementLimit(g.handle, g.default_pl_mw)
        nvml.shutdown()


if __name__ == "__main__":
    sys.exit(main())
