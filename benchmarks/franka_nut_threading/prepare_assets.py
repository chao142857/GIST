"""Generate standalone collision-only Factory USDs in the pinned USD runtime."""

import math
from pathlib import Path
import hashlib
import json

from franka_protocol_v6 import FACTORY, SLIM_ASSETS
from franka_variants_v6 import VARIANTS


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


NATIVE_SHA256 = {
    "factory_bolt_m16.usd": "29bf74da441b636e02982721c2a8103f0035561b0beb45072fed5cdfc5c81cf0",
    "factory_nut_m16.usd": "f212a7f5664843abab3ec7d556ebf68ca99d4ad0880121978a45e445ad59431a",
    "franka_mimic.usd": "86d0017a093669b222a8c640bf581cc3e3715035aa7c596600f478da011f6c8e",
}


def crest_radius(points, axial_scale, bolt):
    """Conservative crest radius across azimuth sectors in the threaded interior."""
    sectors = [[] for _ in range(24)]
    lo, hi = (.016, .030) if bolt else (.012, .021)
    for x, y, z in points:
        if lo * axial_scale < z < hi * axial_scale:
            index = int((math.atan2(y, x) % math.tau) / math.tau * len(sectors)) % len(sectors)
            sectors[index].append(math.hypot(x, y))
    if not all(sectors):
        raise RuntimeError("Thread mesh does not cover all angular sectors")
    return min(map(max, sectors)) if bolt else max(map(min, sectors))


def inventory(stage):
    from pxr import UsdGeom, UsdPhysics

    collision = {}
    cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        info = {"type": prim.GetTypeName()}
        if prim.IsA(UsdGeom.Mesh):
            points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            xyz = list(map(cache.GetLocalToWorldTransform(prim).Transform, points))
            info.update(vertex_count=len(xyz), minimum=[min(v[i] for v in xyz) for i in range(3)],
                        maximum=[max(v[i] for v in xyz) for i in range(3)])
        collision[str(prim.GetPath())] = info
    return collision


def baked_vertex(xyz, scale, c_bolt=1.):
    x, y, z = xyz
    # The native single bolt mesh has a broad hex foot and an 8 mm stud.
    # Preserve every vertex outside the stud envelope, including the wrench flats.
    radial = c_bolt if math.hypot(x, y) <= .00805 and z > .00001 else 1.
    return (x * scale[0] * radial, y * scale[1] * radial, z * scale[2])


def form_thread(points, bolt):
    """Advance the bolt's working helix and bevel its entry, preserving native flank depth."""
    import numpy as np

    xyz = np.asarray(points, dtype=np.float64).copy()
    if not bolt:
        return xyz
    center = (xyz[:, :2].min(axis=0) + xyz[:, :2].max(axis=0)) / 2
    z = xyz[:, 2].copy()
    advance = .00110
    blend = np.clip((z - .010) / .012, 0., 1.)
    angle = math.tau * (advance / .002) * blend
    x, y = (xyz[:, :2] - center).T.copy()
    xyz[:, 0] = center[0] + np.cos(angle) * x - np.sin(angle) * y
    xyz[:, 1] = center[1] + np.sin(angle) * x + np.cos(angle) * y
    bevel = np.clip((z.max() - z) / .0014, 0., 1.)
    xyz[:, 2] += advance * blend * bevel

    # Turn down only the incomplete end of the stud to the native root radius.
    major, root = .007842, .006385
    xy = xyz[:, :2] - center
    radius = np.linalg.norm(xy, axis=1)
    bevel_radius = root + (major - root) * np.clip((.0336 - z) / .00030, 0., 1.)
    formed = np.where(z > .0333, np.minimum(radius, bevel_radius), radius)
    ratio = np.divide(formed - radius, radius, out=np.zeros_like(radius), where=radius > 0.)
    xyz[:, :2] = center + xy * (1. + ratio)[:, None]
    return xyz


def build(source, target, scale, c_bolt=1., nominal_mass=None):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

    original = Usd.Stage.Open(str(source))
    if original is None:
        raise RuntimeError(f"Cannot open native asset {source}")
    if len([layer for layer in original.GetUsedLayers() if not layer.anonymous]) != 1:
        raise RuntimeError(f"Unexpected references in {source}")
    baseline = inventory(original)
    layer = Sdf.Layer.CreateAnonymous()
    layer.TransferContent(original.GetRootLayer())
    stage = Usd.Stage.Open(layer)
    remove = [p.GetPath() for p in stage.Traverse() if p.GetName().lower() in {"visuals", "looks"}]
    for path in remove:
        if any(k.HasPrefix(path) for k in map(Sdf.Path, baseline)):
            raise RuntimeError(f"Refusing to remove collision subtree {path}")
    for prim in stage.Traverse():
        for relationship in prim.GetAuthoredRelationships():
            targets = relationship.GetTargets()
            if any(t.HasPrefix(path) for t in targets for path in remove):
                if relationship.GetName() != "material:binding":
                    raise RuntimeError(f"Unexpected relationship to removed visuals on {prim.GetPath()}")
                prim.RemoveProperty(relationship.GetName())
        for name in prim.GetAuthoredPropertyNames():
            if name == "normals" or name.startswith(("primvars:st", "primvars:normals", "primvars:display")):
                prim.RemoveProperty(name)
    for path in remove:
        stage.RemovePrim(path)
    expected_points = {}
    if source.name.startswith(("factory_nut", "factory_bolt")):
        if not baseline or any(info["type"] != "Mesh" for info in baseline.values()):
            raise RuntimeError(f"Expected actual Factory collision meshes in {source}")

        cache = UsdGeom.XformCache()
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                transform = cache.GetLocalToWorldTransform(prim)
                inverse = transform.GetInverse()
                points = []
                expected_points[str(prim.GetPath())] = expected = []
                native_points = [transform.Transform(p) for p in mesh.GetPointsAttr().Get()]
                native_points = form_thread(native_points, source.name.startswith("factory_bolt"))
                for w in native_points:
                    baked = baked_vertex(w, scale, c_bolt)
                    expected.append(baked)
                    points.append(Gf.Vec3f(inverse.Transform(Gf.Vec3d(*baked))))
                points = Vt.Vec3fArray(points)
                if mesh.GetPointsAttr().GetNumTimeSamples():
                    raise RuntimeError("Animated collision geometry is unsupported")
                for name in prim.GetAuthoredPropertyNames():
                    if "cookeddata" in name.lower():
                        prim.RemoveProperty(name)
                mesh.GetPointsAttr().Set(points)
                mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(points))
                if UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != "sdf":
                    raise RuntimeError(f"Expected a native SDF collision mesh at {prim.GetPath()}")
                prim.AddAppliedSchema("PhysxSDFMeshCollisionAPI")
                prim.CreateAttribute("physxSDFMeshCollision:sdfResolution", Sdf.ValueTypeNames.Int,
                                     custom=False, variability=Sdf.VariabilityUniform).Set(512)
        for prim in stage.Traverse():
            if nominal_mass is not None and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(nominal_mass)
            if prim.HasAPI(UsdPhysics.MassAPI):
                mass = UsdPhysics.MassAPI(prim)
                # Recompute explicit centers and inertia for the newly baked shape.
                for attr in (mass.GetCenterOfMassAttr(), mass.GetDiagonalInertiaAttr(), mass.GetPrincipalAxesAttr()):
                    if attr.HasAuthoredValueOpinion():
                        prim.RemoveProperty(attr.GetName())
    temp = target.with_name(target.stem + ".tmp.usd")
    if not layer.Export(str(temp)):
        raise RuntimeError(f"Unable to write {target}")
    reopened = Usd.Stage.Open(str(temp))
    result = inventory(reopened)
    crest = None
    cache = UsdGeom.XformCache()
    for path, expected in expected_points.items():
        mesh = UsdGeom.Mesh.Get(reopened, path)
        if mesh.GetPrim().GetAttribute("physxSDFMeshCollision:sdfResolution").Get() != 512:
            raise RuntimeError(f"Incorrect SDF sampling resolution at {path}")
        original_mesh = UsdGeom.Mesh.Get(original, path)
        for attr in ("faceVertexIndices", "faceVertexCounts"):
            if mesh.GetPrim().GetAttribute(attr).Get() != original_mesh.GetPrim().GetAttribute(attr).Get():
                raise RuntimeError(f"Changed mesh topology in {path}")
        transform = cache.GetLocalToWorldTransform(mesh.GetPrim())
        actual = [transform.Transform(p) for p in mesh.GetPointsAttr().Get()]
        if any(math.dist(a, b) > 2e-7 for a, b in zip(actual, expected, strict=True)):
            raise RuntimeError(f"World-space collision vertices differ in {path}")
        crest = crest_radius(actual, scale[2], source.name.startswith("factory_bolt"))
        if source.name.startswith("factory_nut"):
            center = [(.5 * (min(p[j] for p in actual) + max(p[j] for p in actual))) for j in (0, 1)]
            if math.dist(center, (-.0002 * scale[0], 0.)) > 2.e-7:
                raise RuntimeError(f"Native nut axis lost in {path}")
        if source.name.startswith("factory_bolt"):
            radii = [math.hypot(p[0], p[1]) for p in actual if p[2] > .015 * scale[2]]
            if not radii or abs(max(radii) - .007842 * scale[0] * c_bolt) > .00008 * scale[0]:
                raise RuntimeError(f"Threaded shank major radius out of range in {path}")
    if baseline.keys() != result.keys() or any(
        base["type"] != result[key]["type"] or base.get("vertex_count") != result[key].get("vertex_count")
        or any(abs(a * s - b) > 1.e-6 for field in ("minimum", "maximum")
               for a, b, s in zip(base.get(field, ()), result[key].get(field, ()), scale))
        for key, base in baseline.items()
    ):
        raise RuntimeError(f"Collision inventory mismatch for {target}")
    temp.replace(target)
    return {"native_asset": source.name, "source_sha256": digest(source), "sha256": digest(target),
            "crest_radius_m": crest, "vertex_scale_xyz": scale, "collision": result, "removed_subtrees": list(map(str, remove))}


def main():
    factory = FACTORY
    for name, expected in NATIVE_SHA256.items():
        if digest(factory / name) != expected:
            raise RuntimeError(f"Native Factory input differs from the certified source: {name}")
    SLIM_ASSETS.mkdir(parents=True, exist_ok=True)
    assets = {}
    for variant in VARIANTS:
        scale = (variant.s_xy, variant.s_xy, variant.s_z)
        for part, name, radial, mass in (("nut", variant.held, 1., variant.held_mass),
                                         ("bolt", variant.fixed, variant.c_bolt, None)):
            assets[name] = build(factory / f"factory_{part}_m16.usd", SLIM_ASSETS / name, scale, radial, mass)
            assets[name]["bolt_shank_radial_scale"] = radial
        overlap = assets[variant.fixed]["crest_radius_m"] - assets[variant.held]["crest_radius_m"]
        if overlap <= .00025 * variant.s_xy:
            raise RuntimeError(f"Insufficient radial tooth overlap for {variant.name}: {overlap} m")
        assets[variant.fixed]["radial_tooth_overlap_m"] = overlap
    robot = "franka_mimic.usd"
    assets[robot] = build(factory / robot, SLIM_ASSETS / robot, (1., 1., 1.))
    if {p.name for p in SLIM_ASSETS.glob("*.usd")} != set(assets):
        raise RuntimeError("Unexpected assets in baked output")
    (SLIM_ASSETS / "manifest.json").write_text(json.dumps(assets, indent=2) + "\n")


if __name__ == "__main__":
    main()
