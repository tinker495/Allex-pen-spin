"""Hand, pen and stage as ``MjSpec`` parts, all taken from the assets of the Gymnasium backend.

The pen and the stage are cut out of ``allex_right_hand_pen_scene.xml``. Both MuJoCo backends therefore
simulate the same geometry, contact parameters and floor without repeating any number here.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from functools import partial
from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from ...core import allex_hand as hand
from ...core.allex_hand import CouplingMode
from ...core.pen import PEN_BODY_NAME, PEN_GEOM_NAME
from ..gym_env.resources import ensure_assets

HAND, PEN, SELF_CONTACTS, PEN_CONTACTS = "hand", "pen", "self_contacts", "pen_contacts"
FINGER_LINKS = f"R_({'|'.join(hand.FINGERS)})_.*_Link"


def hand_spec_fn(coupling_mode: CouplingMode = "quartic") -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(ensure_assets(coupling_mode).hand_mjcf))
    # Attaching drops the options of the hand, and mjlab warns about any that is set. MujocoCfg sets them.
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    return spec


def _cut_from_scene(scene: Path, name: str, *, pen: bool) -> mujoco.MjSpec:
    """Either the pen or everything around the hand and pen, with the materials it uses."""
    source = ET.parse(scene).getroot()
    root = ET.Element("mujoco", model=name)
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    if not pen:
        root.append(source.find("visual"))
    parts = [e for e in source.find("worldbody") if (e.get("name") == PEN_BODY_NAME if pen else e.tag != "body")]
    used = {geom.get("material") for part in parts for geom in part.iter("geom")}
    asset = ET.SubElement(root, "asset")
    asset.extend(e for e in source.find("asset") if (e.tag == "texture" and not pen) or (e.tag == "material" and e.get("name") in used))
    ET.SubElement(root, "worldbody").extend(parts)
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


def pen_spec_fn() -> mujoco.MjSpec:
    return _cut_from_scene(ensure_assets().pen_scene_mjcf, "pen", pen=True)


def add_stage(spec: mujoco.MjSpec) -> None:
    """Add the floor, stand, lights and cameras to the assembled scene."""
    stage = _cut_from_scene(ensure_assets().pen_scene_mjcf, "stage", pen=False)
    for name in ("ambient", "diffuse", "specular"):
        setattr(spec.visual.headlight, name, getattr(stage.visual.headlight, name))
    spec.visual.map.znear = stage.visual.map.znear
    spec.attach(stage, prefix="stage/", frame=spec.worldbody.add_frame())


def make_scene_cfg(coupling_mode: CouplingMode = "quartic") -> SceneCfg:
    actuators = EntityArticulationInfoCfg(actuators=(XmlActuatorCfg(target_names_expr=hand.ACTIVE_JOINT_NAMES),))
    self_contacts = ContactSensorCfg(
        name=SELF_CONTACTS,
        primary=ContactMatch("body", FINGER_LINKS, entity=HAND),
        secondary=ContactMatch("subtree", hand.MOUNT_LINK_NAME, entity=HAND),
        fields=("found",),
        reduce="none",
    )
    pen_contacts = ContactSensorCfg(
        name=PEN_CONTACTS,
        primary=ContactMatch("body", hand.HAND_CONTACT_LINK_PATTERN, entity=HAND),
        secondary=ContactMatch("geom", PEN_GEOM_NAME, entity=PEN),
        fields=("force",),
        reduce="netforce",
    )
    return SceneCfg(
        entities={
            HAND: EntityCfg(spec_fn=partial(hand_spec_fn, coupling_mode), articulation=actuators),
            PEN: EntityCfg(spec_fn=pen_spec_fn),
        },
        sensors=(self_contacts, pen_contacts),
        spec_fn=add_stage,
    )
