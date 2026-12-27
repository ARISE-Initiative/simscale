import math
import mujoco


def test(model):
    data = mujoco.MjData(model)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mug")
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if body < 0 or floor < 0:
        return {"pass": False, "reason": "Missing mug body or floor geom"}

    joint = int(model.body_jntadr[body])
    if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
        return {"pass": False, "reason": "Mug requires a freejoint"}
    dof = int(model.jnt_dofadr[joint])
    steps = round(1.0 / float(model.opt.timestep))
    finite = dict.fromkeys(("qpos", "qvel", "qacc", "contacts"), True)
    penetration = 0.0

    def sample():
        nonlocal penetration
        for name in ("qpos", "qvel", "qacc"):
            finite[name] &= all(
                math.isfinite(float(value)) for value in getattr(data, name)
            )
        for contact in data.contact[:data.ncon]:
            distance = float(contact.dist)
            if math.isfinite(distance):
                penetration = max(penetration, -distance)
            else:
                finite["contacts"] = False
        return all(finite.values())

    mujoco.mj_forward(model, data)
    origin = tuple(float(value) for value in data.xpos[body])
    for tick in range(2 * steps):
        if not sample():
            break
        if tick == steps:
            data.qvel[dof] = 0.08
        mujoco.mj_step(model, data)

    if sample():
        mujoco.mj_forward(model, data)
        sample()

    metrics = {
        "max_contact_penetration_m": penetration,
        "final_tilt_deg": None,
        "drift_m": None,
        "final_speed_m_s": None,
    }
    floor_contact = False
    if all(finite.values()):
        cosine = float(data.xmat[body, 8])
        metrics["final_tilt_deg"] = (
            math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
            if math.isfinite(cosine) else None
        )
        metrics["drift_m"] = math.hypot(
            float(data.xpos[body, 0]) - origin[0],
            float(data.xpos[body, 1]) - origin[1],
        )
        metrics["final_speed_m_s"] = math.hypot(
            *map(float, data.qvel[dof:dof + 3])
        )
        for contact in data.contact[:data.ncon]:
            first, second = int(contact.geom1), int(contact.geom2)
            if first < 0 or second < 0:
                continue
            floor_contact |= bool(
                contact.dist <= 0
                and (
                    (first == floor and model.geom_bodyid[second] == body)
                    or (second == floor and model.geom_bodyid[first] == body)
                )
            )

    finite["metrics"] = all(
        value is not None and math.isfinite(value)
        for value in metrics.values()
    )
    metrics = {
        name: value if value is not None and math.isfinite(value) else None
        for name, value in metrics.items()
    }
    limits = {
        "max_contact_penetration_m": 0.002,
        "final_tilt_deg": 10.0,
        "drift_m": 0.05,
        "final_speed_m_s": 0.05,
    }
    reasons = []
    if not all(finite.values()):
        reasons.append("Non-finite state or metrics")
    if any(warning.number for warning in data.warning):
        reasons.append("MuJoCo warning")
    if not math.isfinite(data.time) or abs(data.time - 2.0) > 1e-6:
        reasons.append("Simulation did not complete two seconds")
    if not floor_contact:
        reasons.append("No final floor contact")
    for name, limit in limits.items():
        if metrics[name] is not None and metrics[name] > limit:
            reasons.append(f"{name} exceeds {limit}")

    return {
        **metrics,
        "finite_checks": finite,
        "floor_contact": floor_contact,
        "limits": limits,
        "pass": not reasons,
        "reason": "; ".join(reasons) if reasons else "ok",
    }