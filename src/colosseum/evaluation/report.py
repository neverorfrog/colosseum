"""Human-readable Markdown summary and issue detector for evaluation reports.

Works directly on ``results.json`` dicts (no task imports) and can be run standalone:
  pixi run python -m colosseum.evaluation.report evaluations/<run>/results.json [baseline/results.json]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any


def _fmt(val: float | None, fmt: str = ".2f", scale: float = 1.0, suffix: str = "") -> str:
  if val is None or not math.isfinite(val):
    return "—"
  return f"{val * scale:{fmt}}{suffix}"


def _pool_case(rows: list[dict[str, Any]]) -> dict[str, Any]:
  """Aggregate across seeds for one (candidate, case) pair."""
  episodes = sum(r.get("episodes", 0) for r in rows)
  terminated = sum(r.get("terminated", 0) for r in rows)
  dur = (
    sum(r.get("mean_duration_s", 0.0) * r.get("episodes", 0) for r in rows) / max(1, episodes)
  )

  def avg_dict(key: str) -> dict[str, float | None]:
    keys = sorted({k for r in rows for k in r.get(key, {})})
    out: dict[str, float | None] = {}
    for k in keys:
      vals = [r[key][k] for r in rows if k in r.get(key, {}) and r[key][k] is not None]
      out[k] = sum(vals) / len(vals) if vals else None
    return out

  def max_dict(key: str) -> dict[str, float | None]:
    keys = sorted({k for r in rows for k in r.get(key, {})})
    out: dict[str, float | None] = {}
    for k in keys:
      vals = [r[key][k] for r in rows if k in r.get(key, {}) and r[key][k] is not None]
      out[k] = max(vals) if vals else None
    return out

  return {
    "episodes": episodes,
    "terminated": terminated,
    "mean_duration_s": dur,
    "metrics": avg_dict("metrics"),
    "metrics_p50": avg_dict("metrics_p50"),
    "metrics_p90": avg_dict("metrics_p90"),
    "metrics_max": max_dict("metrics_max"),
  }


def _group_cases(candidate: dict[str, Any]) -> dict[str, dict[str, Any]]:
  by_case: dict[str, list[dict[str, Any]]] = {}
  for row in candidate.get("results", []):
    by_case.setdefault(row["case"], []).append(row)
  return {name: _pool_case(rows) for name, rows in by_case.items()}


def _is_locomotion(cases: dict[str, dict[str, Any]]) -> bool:
  loco_markers = {"stand", "real_stand", "forward_1", "real_forward_1", "turn_1", "stop", "start_fwd"}
  return bool(loco_markers & set(cases.keys()))


def _check_hi(
  alerts: list[tuple[str, str, str]],
  case: str,
  label: str,
  val: float | None,
  warn: float,
  fail: float,
  fmt: str = ".2f",
  scale: float = 1.0,
  unit: str = "",
) -> None:
  if val is None or not math.isfinite(val):
    return
  v = val * scale
  if v > fail:
    alerts.append(("FAIL", case, f"{label}={v:{fmt}}{unit} (>{fail:{fmt}}{unit})"))
  elif v > warn:
    alerts.append(("WARN", case, f"{label}={v:{fmt}}{unit} (>{warn:{fmt}}{unit})"))


def _check_lo(
  alerts: list[tuple[str, str, str]],
  case: str,
  label: str,
  val: float | None,
  warn: float,
  fail: float,
  fmt: str = ".2f",
  scale: float = 1.0,
  unit: str = "",
) -> None:
  if val is None or not math.isfinite(val):
    return
  v = val * scale
  if v < fail:
    alerts.append(("FAIL", case, f"{label}={v:{fmt}}{unit} (<{fail:{fmt}}{unit})"))
  elif v < warn:
    alerts.append(("WARN", case, f"{label}={v:{fmt}}{unit} (<{warn:{fmt}}{unit})"))


def detect_locomotion_alerts(cases: dict[str, dict[str, Any]]) -> list[tuple[str, str, str]]:
  """Return list of (severity, case_name, message) for all detected locomotion issues."""
  alerts: list[tuple[str, str, str]] = []
  for name, c in cases.items():
    m = c["metrics"]
    p90 = c["metrics_p90"]
    mx = c["metrics_max"]
    if c["terminated"] > 0:
      alerts.append(("FAIL", name, f"falls={c['terminated']}/{c['episodes']}"))

    if name in ("stand", "push_stand", "real_stand"):
      _check_hi(alerts, name, "base_tilt", m.get("base_tilt"), 0.035, 0.060, ".3f")
      _check_hi(alerts, name, "yaw_drift", m.get("eval/yaw_drift_deg"), 4.0, 8.0, ".1f", 1.0, "°")
      _check_hi(
        alerts, name, "|hip_yaw|", m.get("eval/stand_hip_yaw_abs_deg"), 4.0, 8.0, ".1f", 1.0, "°"
      )
      _check_hi(
        alerts, name, "stagger", m.get("eval/stand_feet_stagger_m"), 4.0, 7.0, ".1f", 100.0, "cm"
      )
      if name == "real_stand":
        _check_hi(alerts, name, "hf_gyro", m.get("eval/rp_rate_hf_rms"), 0.025, 0.050, ".3f")
        _check_hi(alerts, name, "knee_jerk", m.get("joint_jerk/knee"), 500.0, 1500.0, ".0f")

    elif name.startswith("slow_push_"):
      _check_hi(
        alerts, name, "peak_pitch", m.get("eval/slow_push_peak_pitch_deg"), 10.0, 15.0, ".1f", 1.0, "°"
      )
      _check_hi(
        alerts, name, "com_max", m.get("eval/slow_push_com_max_cm"), 10.0, 13.0, ".1f", 1.0, "cm"
      )

    elif name in ("start_fwd", "start_back"):
      _check_hi(
        alerts, name, "1st_step", m.get("eval/start_first_step_s"), 0.45, 0.65, ".2f", 1.0, "s"
      )
      # Foot site is centered on the sole (T2 half-length ~10.75 cm to both toe and heel).
      _check_hi(
        alerts, name, "CoM_ahead", m.get("eval/start_com_ahead_cm"), 7.0, 10.5, ".1f", 1.0, "cm"
      )
      _check_lo(
        alerts, name, "z_drop", m.get("eval/start_z_drop_cm"), -1.0, -2.0, ".1f", 1.0, "cm"
      )

    elif name.startswith("stop"):
      _check_hi(
        alerts, name, "stagger_mean", m.get("eval/stop_feet_stagger_m"), 5.0, 8.0, ".1f", 100.0, "cm"
      )
      _check_hi(
        alerts, name, "stagger_p90", p90.get("eval/stop_feet_stagger_m"), 7.0, 10.0, ".1f", 100.0, "cm"
      )
      _check_hi(
        alerts, name, "settle_s", m.get("eval/stop_settle_s"), 1.2, 2.0, ".2f", 1.0, "s"
      )
      _check_hi(
        alerts, name, "brake_roll", m.get("eval/stop_brake_roll_max_deg"), 2.5, 3.5, ".1f", 1.0, "°"
      )
      _check_hi(
        alerts, name, "waist_roll", m.get("eval/stop_waist_roll_max_deg"), 6.0, 10.0, ".1f", 1.0, "°"
      )
      _check_hi(
        alerts, name, "foot_slip", m.get("eval/stop_foot_slip_max"), 0.8, 1.2, ".2f", 1.0, "m/s"
      )

    elif name.startswith("turn_"):
      _check_hi(
        alerts, name, "waist_yaw_rms", m.get("eval/waist_yaw_rms_deg"), 6.0, 10.0, ".1f", 1.0, "°"
      )
      _check_hi(
        alerts, name, "waist_yaw_max", mx.get("eval/waist_yaw_max_deg") or m.get("eval/waist_yaw_max_deg"), 12.0, 18.0, ".1f", 1.0, "°"
      )
      _check_hi(
        alerts, name, "pelvis_lag", m.get("eval/pelvis_yaw_lag_rad_s"), 0.22, 0.35, ".2f", 1.0, "rad/s"
      )
      _check_hi(
        alerts, name, "ds_pause_max", m.get("eval/ds_pause_max_s"), 0.40, 0.80, ".2f", 1.0, "s"
      )
      _check_hi(alerts, name, "isi_cv", m.get("eval/isi_cv"), 0.35, 0.55, ".2f")
      _check_lo(alerts, name, "step_alt", m.get("eval/step_alternation"), 0.85, 0.70, ".2f")
      _check_hi(alerts, name, "double_sup", m.get("gait/double_support"), 0.45, 0.60, ".2f")

    elif (
      name.startswith("forward_")
      or name.startswith("backward_")
      or name.startswith("lateral_")
      or name in ("real_forward_1", "real_backward_-0.5", "push_walk")
    ):
      _check_hi(alerts, name, "isi_cv", m.get("eval/isi_cv"), 0.15, 0.25, ".2f")
      if name.startswith("forward_") or name.startswith("backward_"):
        _check_hi(alerts, name, "step_len_cv", m.get("eval/step_len_cv"), 0.10, 0.18, ".2f")
      if name in ("forward_0.3", "forward_0.5", "forward_0.6", "forward_1"):
        _check_lo(
          alerts, name, "arm_hang", m.get("eval/arm_hang_deg"), -10.0, -15.0, ".1f", 1.0, "°"
        )
        _check_lo(
          alerts, name, "wrist_ahead", m.get("eval/wrist_ahead_cm"), 2.0, 0.0, ".1f", 1.0, "cm"
        )
      _check_hi(
        alerts, name, "trunk_roll", m.get("eval/trunk_roll_rms_deg"), 1.5, 2.5, ".2f", 1.0, "°"
      )
      is_walk = (
        name in ("forward_0.3", "forward_0.5", "forward_0.6", "forward_1", "real_forward_1")
        or name.startswith("backward_")
        or name.startswith("lateral_")
        or name == "real_backward_-0.5"
      )
      if is_walk:
        _check_hi(alerts, name, "flight", m.get("gait/flight"), 0.03, 0.10, ".3f")
        _check_hi(
          alerts, name, "td_force", m.get("eval/touchdown_force_n"), 400.0, 600.0, ".0f", 1.0, "N"
        )
      if name in ("real_forward_1", "real_backward_-0.5"):
        _check_hi(alerts, name, "hf_gyro", m.get("eval/rp_rate_hf_rms"), 0.12, 0.18, ".3f")
        _check_hi(alerts, name, "knee_jerk", m.get("joint_jerk/knee"), 2500.0, 3500.0, ".0f")

    elif name.startswith("rough_"):
      _check_hi(alerts, name, "xy_err", m.get("cmd_xy_error/vx"), 0.35, 0.60, ".3f")
      _check_hi(
        alerts, name, "td_force", m.get("eval/touchdown_force_n"), 500.0, 750.0, ".0f", 1.0, "N"
      )

  return alerts


def _case_status(case_name: str, alerts: list[tuple[str, str, str]]) -> str:
  sevs = {sev for sev, c, _ in alerts if c == case_name}
  if "FAIL" in sevs:
    return "FAIL"
  if "WARN" in sevs:
    return "WARN"
  return "OK"


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
  if not rows:
    return []
  widths = [len(h) for h in headers]
  for r in rows:
    for i, cell in enumerate(r):
      widths[i] = max(widths[i], len(cell))
  lines = [
    "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |",
    "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |",
  ]
  for r in rows:
    lines.append("| " + " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(r)) + " |")
  return lines


def _format_locomotion_candidate(candidate: dict[str, Any]) -> list[str]:
  cases = _group_cases(candidate)
  alerts = detect_locomotion_alerts(cases)
  total_ep = sum(c["episodes"] for c in cases.values())
  total_falls = sum(c["terminated"] for c in cases.values())
  n_fail = sum(1 for s, _, _ in alerts if s == "FAIL")
  n_warn = sum(1 for s, _, _ in alerts if s == "WARN")

  lines = [
    f"## {candidate['id']} — `{candidate['task']}`",
    f"- **Checkpoint:** `{candidate['checkpoint']}`",
    f"- **Status:** `{candidate.get('status', 'unknown')}` | **Falls:** `{total_falls}/{total_ep}` | **Alerts:** `{n_fail} FAIL`, `{n_warn} WARN`",
    "",
  ]

  if alerts:
    lines.append("### Detected Issues")
    grouped: dict[tuple[str, str], list[str]] = {}
    for sev, cname, msg in alerts:
      grouped.setdefault((sev, cname), []).append(msg)
    for sev in ("FAIL", "WARN"):
      for (s, cname), msgs in grouped.items():
        if s == sev:
          lines.append(f"- **[{sev}] `{cname}`:** " + ", ".join(msgs))
    lines.append("")
  else:
    lines.append("### Detected Issues\n- None (all checks OK).\n")

  # 1. Standing & Balance
  stand_names = [n for n in ("stand", "push_stand", "real_stand") if n in cases]
  if stand_names:
    lines.append("### 1. Standing & Balance")
    rows = []
    for n in stand_names:
      c = cases[n]
      m = c["metrics"]
      rows.append([
        n,
        _case_status(n, alerts),
        f"{c['terminated']}/{c['episodes']}",
        _fmt(m.get("base_tilt"), ".3f"),
        _fmt(m.get("eval/yaw_drift_deg"), ".2f", suffix="°"),
        _fmt(m.get("eval/stand_hip_yaw_abs_deg"), ".1f", suffix="°"),
        _fmt(m.get("eval/stand_feet_stagger_m"), ".1f", 100.0, "cm"),
        _fmt(m.get("eval/rp_rate_rms"), ".3f"),
        _fmt(m.get("eval/rp_rate_hf_rms"), ".3f"),
        _fmt(m.get("eval/arm_shoulder_std_deg"), ".2f", suffix="°"),
        _fmt(m.get("joint_jerk/knee"), ".0f"),
      ])
    lines += _md_table(
      ["Case", "Status", "Falls", "Tilt", "YawDrift", "|HipYaw|", "Stagger", "RP_rate", "HF_Gyro", "ArmStd", "KneeJerk"],
      rows,
    )
    lines.append("")

  # 1b. Slow Sustained Pulls from Stand
  sp_names = [n for n in ("slow_push_back", "slow_push_fwd") if n in cases]
  if sp_names:
    lines.append("### 1b. Slow Sustained Pulls from Stand (40 N ramped)")
    rows = []
    for n in sp_names:
      c = cases[n]
      m = c["metrics"]
      rows.append([
        n,
        _case_status(n, alerts),
        f"{c['terminated']}/{c['episodes']}",
        _fmt(m.get("eval/slow_push_first_step_s"), ".2f", suffix="s"),
        _fmt(m.get("eval/slow_push_peak_pitch_deg"), ".1f", suffix="°"),
        _fmt(m.get("eval/slow_push_min_pitch_deg"), "+.1f", suffix="°"),
        _fmt(m.get("eval/slow_push_com_max_cm"), ".1f", suffix="cm"),
      ])
    lines += _md_table(
      ["Case", "Status", "Falls", "1stStep", "Peak|Pitch|", "MinPitch", "Max|CoM|"],
      rows,
    )
    lines.append("")

  # 2. Ramped Starts
  start_names = [n for n in ("start_fwd", "start_back") if n in cases]
  if start_names:
    lines.append("### 2. Ramped Starts from Stand (0.7 m/s²)")
    rows = []
    for n in start_names:
      c = cases[n]
      m, p90 = c["metrics"], c["metrics_p90"]
      rows.append([
        n,
        _case_status(n, alerts),
        f"{c['terminated']}/{c['episodes']}",
        f"{_fmt(m.get('eval/start_first_step_s'), '.2f')} / {_fmt(p90.get('eval/start_first_step_s'), '.2f')}s",
        _fmt(m.get("eval/start_com_ahead_cm"), "+.1f", suffix="cm"),
        _fmt(m.get("eval/start_z_drop_cm"), "+.1f", suffix="cm"),
        _fmt(m.get("eval/start_pitch_delta_peak_deg"), ".1f", suffix="°"),
      ])
    lines += _md_table(
      ["Case", "Status", "Falls", "1stStep (mean/p90)", "CoM_ahead@LO", "z_drop", "PeakΔPitch"],
      rows,
    )
    lines.append("")

  # 3. Mid-Stride Stopping
  stop_names = [n for n in ("stop_slow", "stop", "stop_fast", "stop_turn") if n in cases]
  if stop_names:
    lines.append("### 3. Mid-Stride Stopping (phase-spread across gait cycle)")
    rows = []
    for n in stop_names:
      c = cases[n]
      m, p90, mx = c["metrics"], c["metrics_p90"], c["metrics_max"]
      stag = (
        f"{_fmt(m.get('eval/stop_feet_stagger_m'), '.1f', 100.0)} / "
        f"{_fmt(p90.get('eval/stop_feet_stagger_m'), '.1f', 100.0)} / "
        f"{_fmt(mx.get('eval/stop_feet_stagger_m'), '.1f', 100.0)}cm"
      )
      rows.append([
        n,
        _case_status(n, alerts),
        f"{c['terminated']}/{c['episodes']}",
        _fmt(m.get("eval/stop_settle_s"), ".2f", suffix="s"),
        stag,
        _fmt(m.get("eval/stop_min_pitch_deg"), "+.1f", suffix="°"),
        _fmt(m.get("eval/stop_brake_roll_max_deg"), ".1f", suffix="°"),
        _fmt(m.get("eval/stop_waist_roll_max_deg"), ".1f", suffix="°"),
        _fmt(m.get("eval/stop_foot_slip_max"), ".2f", suffix="m/s"),
      ])
    lines += _md_table(
      ["Case", "Status", "Falls", "Settle", "Stagger (mean/p90/max)", "MinPitch", "BrakeRoll", "WaistRoll", "FootSlip"],
      rows,
    )
    lines.append("")

  # 4. Pure Rotation
  turn_names = [n for n in ("turn_-1", "turn_-0.5", "turn_0.5", "turn_1") if n in cases]
  if turn_names:
    lines.append("### 4. Pure Rotation")
    rows = []
    for n in turn_names:
      c = cases[n]
      m, mx = c["metrics"], c["metrics_max"]
      wy = f"{_fmt(m.get('eval/waist_yaw_rms_deg'), '.1f')} / {_fmt(mx.get('eval/waist_yaw_max_deg'), '.1f')}°"
      rows.append([
        n,
        _case_status(n, alerts),
        f"{c['terminated']}/{c['episodes']}",
        _fmt(m.get("cmd_yaw_error/wz"), ".3f"),
        _fmt(m.get("gait/double_support"), ".2f"),
        _fmt(m.get("eval/ds_pause_max_s"), ".2f", suffix="s"),
        _fmt(m.get("eval/isi_cv"), ".2f"),
        _fmt(m.get("eval/step_alternation"), ".2f"),
        wy,
        _fmt(m.get("eval/pelvis_yaw_lag_rad_s"), ".2f"),
      ])
    lines += _md_table(
      ["Case", "Status", "Falls", "YawErr", "DS", "DSPauseMax", "ISI_CV", "Alt", "WaistYaw(rms/max)", "PelvisLag"],
      rows,
    )
    lines.append("")

  # 5. Walking, Running & Stress
  walk_order = (
    "forward_0.3",
    "forward_0.5",
    "forward_0.6",
    "forward_1",
    "forward_1.5",
    "forward_2",
    "backward_-0.5",
    "lateral_-0.5",
    "lateral_0.5",
    "lateral_1",
    "push_walk",
    "real_forward_1",
    "real_backward_-0.5",
  )
  walk_names = [n for n in walk_order if n in cases]
  if walk_names:
    lines.append("### 5. Walking, Running & Stress")
    rows = []
    for n in walk_names:
      c = cases[n]
      m = c["metrics"]
      xy_err = (
        m.get("cmd_xy_error/vy")
        if n.startswith("lateral_")
        else m.get("cmd_xy_error/vx")
      )
      rows.append([
        n,
        _case_status(n, alerts),
        f"{c['terminated']}/{c['episodes']}",
        _fmt(xy_err, ".3f"),
        _fmt(m.get("eval/cadence_hz"), ".2f"),
        _fmt(m.get("eval/isi_cv"), ".2f"),
        _fmt(m.get("eval/step_len_cv"), ".2f"),
        _fmt(m.get("gait/flight"), ".3f"),
        _fmt(m.get("eval/trunk_roll_rms_deg"), ".2f", suffix="°"),
        _fmt(m.get("eval/rp_rate_rms"), ".3f"),
        _fmt(m.get("eval/rp_rate_hf_rms"), ".3f"),
        _fmt(m.get("eval/arm_hang_deg"), "+.1f", suffix="°"),
        _fmt(m.get("eval/wrist_ahead_cm"), "+.1f", suffix="cm"),
        _fmt(m.get("eval/arm_elbow_bend_mean_deg"), ".0f", suffix="°"),
        _fmt(m.get("eval/touchdown_force_n"), ".0f", suffix="N"),
        _fmt(m.get("joint_jerk/knee"), ".0f"),
      ])
    lines += _md_table(
      ["Case", "Status", "Falls", "XYErr", "CadHz", "ISI_CV", "SL_CV", "Flight", "TRoll", "RPR", "HF_Gyro", "ArmHang", "WristX", "Elbow", "TDFrc", "KneeJerk"],
      rows,
    )
    lines.append("")

  # 6. Rough Terrain
  rough_order = ("rough_bumps", "rough_random", "rough_slope", "rough_steps")
  rough_names = [n for n in rough_order if n in cases]
  if rough_names:
    lines.append("### 6. Rough Terrain")
    rows = []
    for n in rough_names:
      c = cases[n]
      m = c["metrics"]
      rows.append([
        n,
        _case_status(n, alerts),
        f"{c['terminated']}/{c['episodes']}",
        _fmt(m.get("cmd_xy_error/vx"), ".3f"),
        _fmt(m.get("eval/cadence_hz"), ".2f"),
        _fmt(m.get("eval/trunk_roll_rms_deg"), ".2f", suffix="°"),
        _fmt(m.get("eval/rp_rate_rms"), ".3f"),
        _fmt(m.get("eval/rp_rate_hf_rms"), ".3f"),
        _fmt(m.get("eval/touchdown_force_n"), ".0f", suffix="N"),
        _fmt(m.get("eval/foot_force_peak_n"), ".0f", suffix="N"),
        _fmt(m.get("joint_jerk/knee"), ".0f"),
      ])
    lines += _md_table(
      ["Case", "Status", "Falls", "XYErr", "CadHz", "TRoll", "RPR", "HF_Gyro", "TDFrc", "PeakF", "KneeJerk"],
      rows,
    )
    lines.append("")

  return lines


def _format_generic_candidate(candidate: dict[str, Any]) -> list[str]:
  cases = _group_cases(candidate)
  lines = [
    f"## {candidate['id']} — `{candidate['task']}`",
    f"- **Checkpoint:** `{candidate['checkpoint']}`",
    "",
  ]
  rows = []
  for name, c in cases.items():
    top = ", ".join(
      f"{k}={_fmt(v, '.3f')}"
      for k, v in list(c["metrics"].items())[:6]
      if v is not None
    )
    rows.append([
      name,
      f"{c['terminated']}/{c['episodes']}",
      f"{c['mean_duration_s']:.1f}s",
      top,
    ])
  lines += _md_table(["Case", "Terminated", "MeanDur", "Sample Metrics"], rows)
  lines.append("")
  return lines


def format_case_progress(candidate_id: str, task_name: str, case_name: str, seed: int, result: dict[str, Any]) -> str:
  """Compact one-line progress summary printed after each case finishes."""
  m = result.get("metrics", {})
  p90 = result.get("metrics_p90", {})
  bits = [
    f"ep={result['episodes']}",
    f"falls={result['terminated']}",
    f"dur={result['mean_duration_s']:.1f}s",
  ]
  if case_name in ("stand", "push_stand", "real_stand"):
    bits += [
      f"tilt={_fmt(m.get('base_tilt'), '.3f')}",
      f"yawDrift={_fmt(m.get('eval/yaw_drift_deg'), '.1f')}°",
      f"|hipYaw|={_fmt(m.get('eval/stand_hip_yaw_abs_deg'), '.1f')}°",
    ]
  elif case_name.startswith("start_"):
    bits += [
      f"1stStep={_fmt(m.get('eval/start_first_step_s'), '.2f')}s",
      f"CoM={_fmt(m.get('eval/start_com_ahead_cm'), '+.1f')}cm",
      f"zDrop={_fmt(m.get('eval/start_z_drop_cm'), '+.1f')}cm",
    ]
  elif case_name.startswith("stop"):
    bits += [
      f"settle={_fmt(m.get('eval/stop_settle_s'), '.2f')}s",
      f"stag={_fmt(m.get('eval/stop_feet_stagger_m'), '.1f', 100.0)}/{_fmt(p90.get('eval/stop_feet_stagger_m'), '.1f', 100.0)}cm",
      f"roll={_fmt(m.get('eval/stop_brake_roll_max_deg'), '.1f')}°",
    ]
  elif case_name.startswith("turn_"):
    bits += [
      f"DS={_fmt(m.get('gait/double_support'), '.2f')}",
      f"DSMax={_fmt(m.get('eval/ds_pause_max_s'), '.2f')}s",
      f"wYaw={_fmt(m.get('eval/waist_yaw_rms_deg'), '.1f')}°",
      f"isiCV={_fmt(m.get('eval/isi_cv'), '.2f')}",
    ]
  elif any(case_name.startswith(p) for p in ("forward_", "backward_", "lateral_", "real_forward", "real_backward", "push_walk")):
    xy = m.get("cmd_xy_error/vy") if case_name.startswith("lateral_") else m.get("cmd_xy_error/vx")
    bits += [
      f"xyErr={_fmt(xy, '.3f')}",
      f"isiCV={_fmt(m.get('eval/isi_cv'), '.2f')}",
      f"armHang={_fmt(m.get('eval/arm_hang_deg'), '+.1f')}°",
      f"tRoll={_fmt(m.get('eval/trunk_roll_rms_deg'), '.2f')}°",
    ]
  return f"{candidate_id} {task_name} {case_name} (seed={seed}): " + " | ".join(bits)


def format_report(report: dict[str, Any]) -> str:
  """Render an evaluation report dict as human-readable Markdown."""
  lines = [
    "# Evaluation Summary",
    f"- **Created:** `{report.get('created_at', 'unknown')}` | **Seeds:** `{report.get('seeds')}` | **Episodes/case/seed:** `{report.get('episodes_per_case_and_seed')}`",
    "",
  ]
  for cand in report.get("candidates", []):
    cases = _group_cases(cand)
    if _is_locomotion(cases):
      lines += _format_locomotion_candidate(cand)
    else:
      lines += _format_generic_candidate(cand)
  return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> None:
  args = sys.argv[1:] if argv is None else argv
  if not args:
    print("Usage: python -m colosseum.evaluation.report <results.json> [<other_results.json> ...]")
    raise SystemExit(2)
  merged: dict[str, Any] | None = None
  for raw in args:
    p = Path(raw)
    if p.is_dir():
      p = p / "results.json"
    data = json.loads(p.read_text())
    if merged is None:
      merged = {**data, "candidates": list(data.get("candidates", []))}
    else:
      for cand in data.get("candidates", []):
        c = dict(cand)
        c["id"] = f"candidate-{len(merged['candidates'])}"
        merged["candidates"].append(c)
  assert merged is not None
  print(format_report(merged))


if __name__ == "__main__":
  main()
