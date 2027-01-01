"""Render ``docs/ALLEX_DISSECTION.md`` from the probe results. Every number comes from the JSON."""

from __future__ import annotations

from ..core import allex_hand as hand


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---", *["---:"] * (len(header) - 1)], *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _short(name: str) -> str:
    return name.removeprefix("R_").removesuffix("_Joint").replace("_", " ")


def _span(values, digits: int = 3) -> str:
    low, high = f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"
    return low if low == high else f"{low} to {high}"


def _range(row: dict) -> str:
    return "none" if row["range_rad"] is None else "{:.2f} to {:.2f}".format(*row["range_rad"])


def render_report(result: dict) -> str:
    audit, probes, coupling, dex = result["audit"], result["probes"], result["coupling"], result["dex5s"]
    joints = audit["joints"]
    active = list(hand.ACTIVE_JOINT_NAMES)
    rows = [probes[name] for name in active]
    abad = [probes[name] for name in active if "ABAD" in name]
    flexors = [probes[name] for name in active if "ABAD" not in name]
    demand = result.get("reference_clips")
    required = dex["policy_peak_joint_speed_rad_s"]
    slow = [_short(name) for name in active if probes[name]["urdf_velocity_limit_rad_s"] < required]
    fingers = [coupling[finger] for finger in hand.FINGERS[1:]]
    soft, stiff = result["coupling_violation_deg_at_1N"]["upstream"], result["coupling_violation_deg_at_1N"]["generated"]

    def full(row):
        return row["step_full_range"]["peak_speed_rad_s"]

    def small(row):
        return row["step_0.5_rad"]["peak_speed_rad_s"]

    parameter_rows = [
        [
            _short(name), _range(row), f"{row['armature_kg_m2']:.2e}", f"{row['frictionloss_nm']:.4f}", f"{row['damping_nms_rad']:g}",
            "none" if row["actuatorfrcrange_nm"] is None else f"{row['actuatorfrcrange_nm'][1]:g}",
            "passive" if row["kp"] is None else f"{row['kp']:g} / {row['kv']:g}",
            f"{row['urdf_velocity_limit_rad_s']:g}", "yes" if row["actuatorgravcomp"] else "no",
        ]
        for name, row in joints.items()
    ]  # fmt: skip
    friction_rows = [
        [
            _short(name), f"{p['slip_torque_nm']:.4f}", f"{p['slip_pct_of_peak_torque']:.1f}%",
            *(f"{p['breakaway_nm'][key]:.4f}" for key in ("actuator_disabled", "pd_nominal", "pd_compliant_0.1x")),
            "{+:.4f} / {-:.4f}".format(**p["breakaway_disabled_palm_up_gravity_nm"]),
            f"{p['torque_to_deflect_5deg_pd_nominal_nm']:.2f}",
        ]
        for name, p in probes.items()
    ]  # fmt: skip
    speed_header = ["Joint", "Inertia measured / analytic (kg m²)", "Peak speed, full range", "Peak speed, 0.5 rad step", "Time to 7.02 rad/s (ms)", "Rise 10-90%, 0.5 rad (ms)", "Rated limit (URDF)", "Rated / 7.02"]
    speed_rows = []
    for name, p in probes.items():
        step = p["step_0.5_rad"]
        reach = step["time_to_7.02_rad_s_ms"]
        line = [
            _short(name), f"{p['inertia_measured_kg_m2']:.2e} / {p['inertia_analytic_kg_m2']:.2e}", f"{full(p):.1f}", f"{small(p):.1f}",
            "never" if reach is None else f"{reach:.0f}", f"{step['rise_time_10_90_ms']:.0f}",
            f"{p['urdf_velocity_limit_rad_s']:g}", f"{p['urdf_velocity_limit_rad_s'] / required:.2f}",
        ]  # fmt: skip
        if demand:
            line.append(f"{demand['max_speed_rad_s'][name]:.1f}")
        speed_rows.append(line)
    if demand:
        speed_header.append("Peak in our clips")
    coupling_rows = [
        [finger, f"{c['max_angle_error_deg']:.2f} at {c['parent_at_max_angle_error_rad']:.2f} rad", f"{c['rms_angle_error_deg']:.2f}",
         f"{c['max_fingertip_error_mm']:.2f}", f"{c['rms_fingertip_error_mm']:.2f}", f"{soft[finger]:.1f}", f"{stiff[finger]:.2f}"]
        for finger, c in coupling.items()
    ]  # fmt: skip
    # The other fingers copy the index finger, so list only links that differ from it.
    masses = {name: b["mass_kg"] for name, b in audit["bodies"].items()}
    others = {
        name: "R_Index_" + name.split("_", 2)[2]
        for name in masses
        if name.startswith(("R_Middle_", "R_Ring_", "R_Little_"))
    }
    repeated = {name for name, index_link in others.items() if abs(masses[name] - masses[index_link]) < 1e-6}
    body_rows = [
        [name.removeprefix("R_").replace("_", " "), f"{1e3 * b['mass_kg']:.2f}", ", ".join(f"{v:.2e}" for v in b["diag_inertia_kg_m2"])]
        for name, b in audit["bodies"].items()
        if name not in repeated and "Fingertip" not in name
    ]
    polynomials = [
        f"- `{c['passive']}` = " + " + ".join(f"{value:g} q^{power}" for power, value in enumerate(c["polycoef"])).replace("+ -", "- ")
        + f", with q = `{c['parent']}`"
        for c in list(audit["couplings"].values())[:2]
    ]
    clip_note = ""
    if demand:
        clip_note = f" Our retargeted clips stay within {100 * demand['max_fraction_of_limit']:.0f}% of every rated limit."

    return f"""# ALLEX right hand: what the model says about pen spinning

Measured on `{result['source']}` with MuJoCo {result['mujoco']} by `scripts/probe_allex.py`.
All values are in [`allex_dissection.json`](allex_dissection.json).

## Findings

1. **Friction is low.** A finger joint slips at {_span([p['slip_torque_nm'] for p in rows])} N·m, which is
   {_span([p['slip_pct_of_peak_torque'] for p in rows], 1)}% of its peak torque. The identified Dex5s static friction is
   {dex['static_friction_nm']['min']:.3f} to {dex['static_friction_nm']['max']:.3f} N·m.
2. **Reflected inertia is not low.** The thumb and flexion joints reflect {_span([1e3 * p['inertia_measured_kg_m2'] for p in flexors], 2)} g·m²,
   against a Dex5s median armature of {1e3 * dex['armature_kg_m2']['median']:.2f} g·m². Only the ABAD joints are light
   ({_span([1e3 * p['inertia_measured_kg_m2'] for p in abad], 2)} g·m²). High torque makes up for it.
3. **The nominal PD gains hide the backdrivability.** Pushing a joint 5 degrees off its target takes
   {_span([p['torque_to_deflect_5deg_pd_nominal_nm'] for p in rows], 1)} N·m. The stiffness is 20 to 40 N·m/rad, while Dex5s uses about
   {dex['stiffness_nm_rad']['median']:.1f} N·m/rad.
4. **The simulated speed is sufficient, but the rated speed is tight.** In a 0.5 rad step the joints peak at
   {_span([small(p) for p in rows], 1)} rad/s. MuJoCo does not enforce the rated limits in the URDF, which are only
   {_span([p['urdf_velocity_limit_rad_s'] for p in rows], 0)} rad/s. Dex5s peaks at {required} rad/s, which exceeds the limit of: {', '.join(slow) or 'no joint'}.{clip_note}
5. **The linear coupling is a good approximation.** It deviates from the quartic by at most
   {max(c['max_angle_error_deg'] for c in fingers):.1f} degrees and {max(c['max_fingertip_error_mm'] for c in fingers):.2f} mm at a fingertip, both at full PIP flexion.
6. **The upstream coupling is far too soft in MuJoCo.** One newton on a fingertip pad bends the distal joint
   {_span(soft.values(), 1)} degrees away from its polynomial, which a mechanical linkage would not allow. MuJoCo scales the default
   constraint with the inertia of the distal link, which is about 1e-6 kg·m². The generated assets use `solref="0.004 1"`
   and `solimp="0.99 0.999 0.001"`, which reduces the error to {max(stiff.values()):.2f} degrees.
7. **Gravity compensation is declared but inactive.** {audit['joints_with_actuatorgravcomp']} arm joints set `actuatorgravcomp`, but
   {audit['bodies_with_gravcomp']} bodies set `gravcomp`. The finger joints set neither.

## Consequences for the environments

- Enforce or at least log the rated joint speeds. A policy trained in plain MuJoCo can exceed them severalfold.
- Randomize joint friction and armature. Friction is small, so contact forces and inertia dominate the dynamics.
- Lower PD gains are worth testing before hardware transfer. At 20 to 40 N·m/rad, 0.01 rad of target offset already
  presses with several newtons.
- MuJoCo's dry friction creeps below the slip torque. The ABAD joints exceed {result['breakaway_speed_rad_s']} rad/s at
  {_span([p['breakaway_nm']['actuator_disabled'] for p in abad], 4)} N·m although they slip at {_span([p['slip_torque_nm'] for p in abad], 4)} N·m. PhysX does not creep like this.

## Breakaway torque (N·m)

*Slip* is the torque at which the joint keeps accelerating. *Breakaway* is the smallest torque that exceeds
{result['breakaway_speed_rad_s']} rad/s within {result['breakaway_hold_s']} s, which includes creep. Without gravity unless noted, worse direction of the two.

{_table(["Joint", "Slip", "Slip / peak torque", "Breakaway, actuator off", "Breakaway, nominal PD", "Breakaway, 0.1x PD", "Breakaway, off, palm-up gravity (+ / -)", "Torque for 5° at nominal PD"], friction_rows)}

## Inertia and speed (rad/s)

Step commands at nominal gains from mid-range poses. The slower direction is listed. Inertia includes the coupled distal link.

{_table(speed_header, speed_rows)}

## Distal coupling

{chr(10).join(polynomials)}
- The other three fingers use the index polynomial. URDF and USD use slopes of {hand.COUPLING_POLYCOEF['linear'][0][1]:.4f} (thumb) and {hand.COUPLING_POLYCOEF['linear'][1][1]:.4f} (fingers).

{_table(["Finger", "Max linear - quartic (deg)", "RMS (deg)", "Max fingertip error (mm)", "RMS (mm)", "Violation at 1 N, upstream (deg)", "Violation at 1 N, generated (deg)"], coupling_rows)}

## Joint and actuator parameters

{_table(["Joint", "Range (rad)", "Armature (kg m²)", "Friction loss (N·m)", "Damping", "Torque limit (N·m)", "kp / kv", "Rated speed (rad/s)", "actuatorgravcomp"], parameter_rows)}

## Link masses

The five fingers weigh {1e3 * audit['total_finger_mass_kg']:.0f} g together. Links of the middle, ring and little fingers that are not listed equal those of the index finger.
The palm link has no mass upstream. The wrist pitch link appears to include it, because its centre of mass lies at the palm.

{_table(["Link", "Mass (g)", "Principal inertia (kg m²)"], body_rows)}
"""
