"""Export the current MuJoCo vessel to a basic OpenUSD physics asset."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def export(scene, model, parts, finishes):
    scene = Path(scene)
    target = scene.with_name("asset.usdc")
    stage = Usd.Stage.CreateNew(str(target))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    mass = UsdPhysics.MassAPI.Apply(root)
    body = model.body("mug").id
    mass.CreateMassAttr(float(model.body_mass[body]))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, model.body_ipos[body])))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, model.body_inertia[body])))
    q = model.body_iquat[body]
    mass.CreatePrincipalAxesAttr(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))

    def mesh_at(path, mesh):
        prim = UsdGeom.Mesh.Define(stage, path)
        prim.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in mesh.vertices])
        prim.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
        prim.CreateFaceVertexIndicesAttr(mesh.faces.astype(int).ravel().tolist())
        prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        return prim

    materials = []
    for part, finish in zip(("body", "handle"), finishes):
        path = f"/Asset/Looks/{part}"
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
        rgba = finish["rgba"]
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgba[:3]))
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
            float(1. - finish["shininess"]))
        shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*([float(finish["specular"])] * 3)))
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials.append(mat)
        physical = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        physical.CreateDensityAttr(float(finish["density_kg_m3"]))
        physical.CreateStaticFrictionAttr(float(finish["friction"][0]))
        physical.CreateDynamicFrictionAttr(float(finish["friction"][0]))
    for part, mesh, mat in zip(("body", "handle"), parts, materials):
        visual = mesh_at(f"/Asset/Visual/{part}", mesh)
        UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(mat)

    tree = ET.parse(scene)
    count = 0
    for geom in tree.getroot().iter("geom"):
        name = geom.get("name", "")
        if not name.startswith("collision_"):
            continue
        mesh = trimesh.load(str(scene.parent / (name + ".obj")), force="mesh", process=False)
        collision = mesh_at(f"/Asset/Collision/{name}", mesh)
        collision.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(collision.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(collision.GetPrim()).CreateApproximationAttr(
            UsdPhysics.Tokens.convexHull)
        mat = materials[0 if name.startswith("collision_body_") else 1]
        UsdShade.MaterialBindingAPI.Apply(collision.GetPrim()).Bind(mat, materialPurpose="physics")
        count += 1
    stage.GetRootLayer().Save()
    return target, count


def validate(path):
    """Check authored schemas and basic values, without claiming certification."""
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    rigid = bool(root and root.HasAPI(UsdPhysics.RigidBodyAPI))
    mass = UsdPhysics.MassAPI(root) if root and root.HasAPI(UsdPhysics.MassAPI) else None
    m = mass.GetMassAttr().Get() if mass else None
    inertia = mass.GetDiagonalInertiaAttr().Get() if mass else None
    axes = mass.GetPrincipalAxesAttr().Get() if mass else None
    valid_mass = bool(m is not None and np.isfinite(m) and m > 0 and inertia is not None
                      and np.isfinite(list(inertia)).all() and min(inertia) > 0
                      and 2 * max(inertia) <= sum(inertia) + 1e-10
                      and axes is not None and abs(axes.GetLength() - 1) < 1e-4)
    collisions = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    bound = all(UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")[0]
                for p in collisions)
    units = (UsdGeom.GetStageMetersPerUnit(stage) == 1. and UsdGeom.GetStageUpAxis(stage) == "Z"
             and UsdPhysics.GetStageKilogramsPerUnit(stage) == 1.)
    return dict(pass_=bool(rigid and valid_mass and collisions and bound and units),
                rigid_body=rigid, mass_inertia=valid_mass, colliders=len(collisions),
                physics_materials_bound=bound, units_and_axis=units)
