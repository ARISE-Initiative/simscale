from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics
import json,sys
files=list(Path(sys.argv[1]).rglob('*.usda'))
assert len(files)==int(sys.argv[2]),len(files)
errors=[]
for path in files:
    stage=Usd.Stage.Open(str(path.resolve()))
    root=stage.GetDefaultPrim()
    assert root and root.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdPhysics.MassAPI(root).GetMassAttr().Get()>0
    assert UsdGeom.GetStageMetersPerUnit(stage)==1
    assert UsdGeom.GetStageUpAxis(stage)=='Z'
    assert sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse())>=4
    for p in stage.Traverse():
        if p.IsA(UsdGeom.Mesh):
            m=UsdGeom.Mesh(p)
            assert m.ValidateTopology(m.GetFaceVertexIndicesAttr().Get(),m.GetFaceVertexCountsAttr().Get(),len(m.GetPointsAttr().Get()))[0]
            pts=m.GetPointsAttr().Get()
            indices=iter(m.GetFaceVertexIndicesAttr().Get())
            edges=set()
            volume=0
            from pxr import Gf
            for count in m.GetFaceVertexCountsAttr().Get():
                face=[next(indices) for _ in range(count)]
                for a,b in zip(face,face[1:]+face[:1]):
                    assert (a,b) not in edges
                    edges.add((a,b))
                for j in range(1,count-1):
                    volume+=Gf.Dot(pts[face[0]],Gf.Cross(pts[face[j]],pts[face[j+1]]))/6
            assert volume>0 and all((b,a) in edges for a,b in edges),p
    bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'],True,False).ComputeWorldBound(root).ComputeAlignedBox().GetSize()
    expected=json.loads((path.parent/'asset_size.json').read_text())['size']
    errors.append(max(abs(bounds[i]-expected[k]) for i,k in enumerate('xyz')))
print(len(files),'assets, max AABB error (m)',max(errors))
assert max(errors)<1e-6
