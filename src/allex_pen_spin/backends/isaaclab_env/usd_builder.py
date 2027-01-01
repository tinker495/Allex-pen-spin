"""Build self-contained hand and pen USDs with OpenUSD, without starting Kit.

Run python -m allex_pen_spin.backends.isaaclab_env.usd_builder [--verify-only].
The input is the generated, topologically sorted hand URDF. Keep every fixed
link and use sibling rigid prims so both engines can address them by name.
"""

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core.pen import NOMINAL_PEN
from allex_pen_spin.paths import ALLEX_MESH_DIR, GENERATED_ASSET_DIR, HAND_URDF

USD_DIR = GENERATED_ASSET_DIR / "usd"
T = Sdf.ValueTypeNames


def _stage(path):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, path).GetPrim()
    stage.SetDefaultPrim(root)
    return stage, root


def _attr(prim, name, value, dtype=T.Float):
    # OpenUSD outside Kit has no Python bindings for PhysX or MJCF extensions.
    prim.CreateAttribute(name, dtype, custom=False).Set(value)


def _numbers(element, name):
    return np.fromstring(element.attrib[name], sep=" ")


def _pose(node):
    origin = node.find("origin")
    return _numbers(origin, "xyz"), Rotation.from_euler("xyz", _numbers(origin, "rpy"))


def _quat(rot):
    x, y, z, w = rot.as_quat()
    return Gf.Quatf(w, x, y, z)


def _rigid(prim, mass, inertia, center=(0, 0, 0), axes=None):
    UsdPhysics.RigidBodyAPI.Apply(prim)
    api = UsdPhysics.MassAPI.Apply(prim)
    api.CreateMassAttr(float(mass))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    api.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    api.CreatePrincipalAxesAttr(Gf.Quatf(1) if axes is None else axes)
    prim.AddAppliedSchema("PhysxRigidBodyAPI")
    _attr(prim, "physxRigidBody:angularDamping", 0.0)
    _attr(prim, "physxRigidBody:linearDamping", 0.0)


def _material(stage, path, friction):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(friction)
    api.CreateDynamicFrictionAttr(friction)
    api.CreateRestitutionAttr(0)
    return mat


def _collision(prim, material):
    UsdPhysics.CollisionAPI.Apply(prim)
    prim.AddAppliedSchema("PhysxCollisionAPI")
    # Default centimetre-scale offsets engulf the 8 mm radius shaft.
    _attr(prim, "physxCollision:contactOffset", 0.0005)
    _attr(prim, "physxCollision:restOffset", 0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def _geometry(stage, link, colors, material):
    for kind in ("visual", "collision"):
        for i, node in enumerate(link.findall(kind)):
            mesh = node.find("geometry/mesh")
            file = ALLEX_MESH_DIR / Path(mesh.attrib["filename"]).name
            source = trimesh.load_mesh(file)
            obj = UsdGeom.Mesh.Define(stage, f"/Hand/{link.attrib['name']}/{kind}_{i}")
            points = np.asarray(source.vertices * _numbers(mesh, "scale"), dtype=np.float32)
            obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
            obj.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(source.faces), 3, np.int32)))
            obj.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(source.faces.astype(np.int32).ravel()))
            obj.CreateSubdivisionSchemeAttr("none")
            obj.CreateExtentAttr([points.min(0).tolist(), points.max(0).tolist()])
            if kind == "visual":
                obj.CreateDisplayColorAttr([colors[node.find("material").attrib["name"]]])
            else:
                obj.CreateVisibilityAttr("invisible")
                _collision(obj.GetPrim(), material)
                UsdPhysics.MeshCollisionAPI.Apply(obj.GetPrim()).CreateApproximationAttr("convexHull")


def _revolute(joint, node):
    name = node.attrib["name"]
    prim = joint.GetPrim()
    axis = _numbers(node.find("axis"), "xyz")
    letter = "XYZ"[np.argmax(abs(axis))]
    joint.CreateAxisAttr(letter)
    limit = node.find("limit").attrib
    joint.CreateLowerLimitAttr(math.degrees(float(limit["lower"])))
    joint.CreateUpperLimitAttr(math.degrees(float(limit["upper"])))
    mimic = node.find("mimic")
    if mimic is not None:
        target = "/Hand/joints/" + mimic.attrib["joint"]
        slope = float(mimic.attrib["multiplier"])
        # PhysX solves follower + gearing * leader + offset = 0.
        prim.AddAppliedSchema("PhysxMimicJointAPI:rot" + letter)
        prefix = "physxMimicJoint:rot" + letter
        prim.CreateRelationship(prefix + ":referenceJoint", custom=False).SetTargets([target])
        _attr(prim, prefix + ":referenceJointAxis", "rot" + letter, T.Token)
        _attr(prim, prefix + ":gearing", -slope)
        _attr(prim, prefix + ":offset", 0.0)
        # MJWarp gives this schema precedence, allowing a stiff linkage even
        # with the tiny distal inertia. Keep linear references on both engines.
        prim.AddAppliedSchema("MjcEqualityJointAPI")
        prim.CreateRelationship("mjc:target", custom=False).SetTargets([target])
        _attr(prim, "mjc:coef1", slope)
        _attr(prim, "mjc:solref", hand.COUPLING_SOLREF, T.Float2)
        _attr(prim, "mjc:solimp", list(hand.COUPLING_SOLIMP), T.FloatArray)
    else:
        i = hand.ACTIVE_JOINT_NAMES.index(name)
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(math.radians(hand.KP[i]))
        drive.CreateDampingAttr(math.radians(hand.KV[i]))
        drive.CreateMaxForceAttr(hand.EFFORT_LIMIT[i])
        prim.AddAppliedSchema("PhysxJointAxisAPI:angular")
        _attr(prim, "physxJointAxis:angular:armature", hand.ARMATURE[i])
        _attr(prim, "physxJointAxis:angular:staticFrictionEffort", hand.FRICTIONLOSS[i])
        _attr(prim, "physxJointAxis:angular:dynamicFrictionEffort", hand.FRICTIONLOSS[i])
        _attr(prim, "newton:armature", hand.ARMATURE[i])
        _attr(prim, "newton:friction", hand.FRICTIONLOSS[i])
    # USD has no signed axis tokens. Rotate BOTH joint frames on negative axes.
    return Rotation.from_rotvec([np.pi, 0, 0]) if axis.sum() < 0 else Rotation.identity()


def build_hand():
    stage, root = _stage("/Hand")
    UsdPhysics.ArticulationRootAPI.Apply(root)
    root.AddAppliedSchema("PhysxArticulationAPI")
    _attr(root, "physxArticulation:enabledSelfCollisions", True, T.Bool)
    material = _material(stage, "/Hand/material", NOMINAL_PEN.contact.friction[0])
    robot = ET.parse(HAND_URDF)
    colors = {
        m.attrib["name"]: Gf.Vec3f(*_numbers(m.find("color"), "rgba")[:3]) for m in robot.findall("material")
    }
    poses = {hand.MOUNT_LINK_NAME: (np.zeros(3), Rotation.identity())}
    anchor = UsdPhysics.FixedJoint.Define(stage, "/Hand/joints/anchor")
    anchor.CreateBody1Rel().SetTargets(["/Hand/" + hand.MOUNT_LINK_NAME])
    for node in robot.findall("joint"):
        parent, child = (node.find(k).attrib["link"] for k in ("parent", "child"))
        pos, rot = _pose(node)
        base, orientation = poses[parent]
        poses[child] = base + orientation.apply(pos), orientation * rot
        path = "/Hand/joints/" + node.attrib["name"]
        if node.attrib["type"] == "revolute":
            joint = UsdPhysics.RevoluteJoint.Define(stage, path)
            align = _revolute(joint, node)
        else:
            joint = UsdPhysics.FixedJoint.Define(stage, path)
            align = Rotation.identity()
        joint.CreateBody0Rel().SetTargets(["/Hand/" + parent])
        joint.CreateBody1Rel().SetTargets(["/Hand/" + child])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*pos))
        joint.CreateLocalRot0Attr(_quat(rot * align))
        joint.CreateLocalRot1Attr(_quat(align))
    for link in robot.findall("link"):
        name = link.attrib["name"]
        body = UsdGeom.Xform.Define(stage, "/Hand/" + name)
        pos, rot = poses[name]
        body.AddTranslateOp().Set(Gf.Vec3d(*pos))
        body.AddOrientOp().Set(_quat(rot))
        inertial = link.find("inertial")
        center, axes = _pose(inertial)
        inertia = [float(inertial.find("inertia").attrib[k]) for k in ("ixx", "iyy", "izz")]
        _rigid(body.GetPrim(), inertial.find("mass").attrib["value"], inertia, center, _quat(axes))
        _geometry(stage, link, colors, material)
    return stage


def build_pen():
    stage, root = _stage("/Pen")
    pen = NOMINAL_PEN
    _rigid(root, pen.mass, pen.diagonal_inertia)
    mat = _material(stage, "/Pen/material", pen.contact.friction[0])
    for name, side, color in (
        ("pen_shaft", 0, (0.95, 0.94, 0.83)),
        ("pen_front_cap", 1, (1, 0.42, 0.14)),
        ("pen_back_cap", -1, (0.11, 0.45, 0.92)),
    ):
        cyl = UsdGeom.Cylinder.Define(stage, "/Pen/" + name)
        cyl.CreateAxisAttr("X")
        cyl.CreateDisplayColorAttr([color])
        if side:
            cyl.CreateRadiusAttr(pen.radius + 0.0003)
            cyl.CreateHeightAttr(0.0223)
            cyl.AddTranslateOp().Set((side * (pen.half_length - 0.01085), 0, 0))
        else:
            cyl.CreateRadiusAttr(pen.radius)
            cyl.CreateHeightAttr(pen.length)
            # Newton hides colliders when the same rigid body has visual geometry.
            cyl.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            visual = UsdGeom.Cylinder.Define(stage, "/Pen/shaft_visual")
            visual.CreateAxisAttr("X")
            visual.CreateRadiusAttr(pen.radius)
            visual.CreateHeightAttr(pen.length)
            visual.CreateDisplayColorAttr([color])
            prim = cyl.GetPrim()
            _collision(prim, mat)
            _attr(prim, "mjc:condim", pen.contact.condim, T.Int)
            _attr(prim, "mjc:priority", pen.contact.priority, T.Int)
            _attr(prim, "mjc:solref", pen.contact.solref, T.Float2)
            _attr(prim, "mjc:solimp", [*pen.contact.solimp, 0.5, 2.0], T.FloatArray)
            _attr(prim, "mjc:torsionalfriction", pen.contact.friction[1])
            _attr(prim, "mjc:rollingfriction", pen.contact.friction[2])
    return stage


def verify(directory):
    stage = Usd.Stage.Open(str(directory / "allex_right_hand.usd"))
    assert sum(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in stage.Traverse()) == 1
    for name in (hand.MOUNT_LINK_NAME, *hand.MOUNT_CHAIN, *hand.FINGERTIP_NAMES):
        assert stage.GetPrimAtPath("/Hand/" + name).HasAPI(UsdPhysics.RigidBodyAPI)
    fixed = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.FixedJoint):
            joint = UsdPhysics.FixedJoint(prim)
            parent = joint.GetBody0Rel().GetTargets()
            fixed[joint.GetBody1Rel().GetTargets()[0].name] = parent[0].name if parent else None
    parent = None
    for name in (hand.MOUNT_LINK_NAME, *hand.MOUNT_CHAIN):
        assert fixed[name] == parent
        parent = name
    forearm = UsdGeom.Xformable(stage.GetPrimAtPath("/Hand/R_Forearm_Link")).GetLocalTransformation()
    np.testing.assert_allclose(forearm.ExtractTranslation(), hand.forearm_pos_w(), atol=1e-7)
    palm = UsdGeom.Xformable(stage.GetPrimAtPath("/Hand/" + hand.PALM_LINK_NAME)).GetLocalTransformation()
    np.testing.assert_allclose(palm.ExtractTranslation(), hand.PALM_POS_W, atol=1e-7)
    np.testing.assert_allclose(np.array(palm)[:3, :3].T, hand.palm_rotation_w(), atol=1e-6)
    joints = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    assert set(joints) == set(hand.JOINT_NAMES)
    for name, prim in joints.items():
        assert prim.HasAPI(UsdPhysics.DriveAPI, "angular") == (name in hand.ACTIVE_JOINT_NAMES)
        if name in hand.PASSIVE_JOINT_NAMES:
            i = hand.PASSIVE_JOINT_NAMES.index(name)
            prefix = "physxMimicJoint:rot" + prim.GetAttribute("physics:axis").Get()
            expected = [Sdf.Path("/Hand/joints/" + hand.ACTIVE_JOINT_NAMES[hand.COUPLING_PARENT[i]])]
            assert prim.GetRelationship(prefix + ":referenceJoint").GetTargets() == expected
            assert prim.GetRelationship("mjc:target").GetTargets() == expected
            np.testing.assert_allclose(
                [-prim.GetAttribute(prefix + ":gearing").Get(), prim.GetAttribute("mjc:coef1").Get()],
                hand.COUPLING_POLYCOEF["linear"][i][1],
            )
        else:
            i = hand.ACTIVE_JOINT_NAMES.index(name)
            drive = UsdPhysics.DriveAPI(prim, "angular")
            joint = UsdPhysics.RevoluteJoint(prim)
            np.testing.assert_allclose(
                [
                    math.radians(joint.GetLowerLimitAttr().Get()),
                    math.radians(joint.GetUpperLimitAttr().Get()),
                    math.degrees(drive.GetStiffnessAttr().Get()),
                    math.degrees(drive.GetDampingAttr().Get()),
                    drive.GetMaxForceAttr().Get(),
                    prim.GetAttribute("physxJointAxis:angular:armature").Get(),
                    prim.GetAttribute("physxJointAxis:angular:staticFrictionEffort").Get(),
                    prim.GetAttribute("newton:armature").Get(),
                    prim.GetAttribute("newton:friction").Get(),
                ],
                [
                    hand.JOINT_LOWER[i],
                    hand.JOINT_UPPER[i],
                    hand.KP[i],
                    hand.KV[i],
                    hand.EFFORT_LIMIT[i],
                    hand.ARMATURE[i],
                    hand.FRICTIONLOSS[i],
                    hand.ARMATURE[i],
                    hand.FRICTIONLOSS[i],
                ],
                rtol=1e-6,
            )
    stage = Usd.Stage.Open(str(directory / "cylinder_pen.usd"))
    assert stage.GetDefaultPrim().HasAPI(UsdPhysics.RigidBodyAPI)
    np.testing.assert_allclose(
        UsdPhysics.MassAPI(stage.GetDefaultPrim()).GetDiagonalInertiaAttr().Get(), NOMINAL_PEN.diagonal_inertia
    )
    shaft = UsdGeom.Cylinder.Get(stage, "/Pen/pen_shaft")
    visual = UsdGeom.Cylinder.Get(stage, "/Pen/shaft_visual")
    assert shaft.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    assert not visual.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    assert visual.ComputeVisibility() == UsdGeom.Tokens.inherited
    assert shaft.GetAxisAttr().Get() == visual.GetAxisAttr().Get() == "X"
    assert shaft.GetRadiusAttr().Get() == visual.GetRadiusAttr().Get()
    assert shaft.GetHeightAttr().Get() == visual.GetHeightAttr().Get()
    np.testing.assert_allclose(
        [
            shaft.GetRadiusAttr().Get(),
            shaft.GetHeightAttr().Get(),
            UsdPhysics.MassAPI(stage.GetDefaultPrim()).GetMassAttr().Get(),
        ],
        [NOMINAL_PEN.radius, NOMINAL_PEN.length, NOMINAL_PEN.mass],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        USD_DIR.mkdir(parents=True, exist_ok=True)
        for name, builder in (("allex_right_hand", build_hand), ("cylinder_pen", build_pen)):
            stage = builder()
            stage.GetRootLayer().Export(str(USD_DIR / f"{name}.usd"))
    verify(USD_DIR)
    print(f"Verified {USD_DIR}: mounted hand, 15 drives, 5 linear followers, 5 fingertip frames and pen")


if __name__ == "__main__":
    main()
