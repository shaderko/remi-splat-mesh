from pathlib import Path
import numpy as np
import pytest
from splatmesh import GaussianSplats,Mesh
from splatmesh.meshing import clean_mesh
from splatmesh.topology import topology
from splatmesh.adaptive.backend import reconstruct,AdaptiveConfig,native_clean

def spheres(centres,scale=.08):
 p=np.repeat(np.asarray(centres,dtype=float),9,axis=0);return GaussianSplats(p,np.full((len(p),3),scale),np.tile([1.,0,0,0],(len(p),1)),np.full(len(p),.95/9))
BOUNDS=((-0.5,-0.5,-0.5),(0.5,0.5,0.5))

def test_adaptive_transition_sphere_is_closed_and_uses_both_levels():
 mesh,stats,_=reconstruct(spheres([[.017,.011,.007]]),AdaptiveConfig(resolution=64,bounds=BOUNDS,sparse_level=.05,verify_coarse_placement=True,min_component_faces=0,taubin_iterations=0))
 t=topology(mesh);assert t['components']==1;assert t['boundary_edges']==0;assert t['nonmanifold_edges']==0;assert stats['coarse_surface_leaves']>0;assert stats['fine_surface_leaves']>0
 expected=.08*np.sqrt(2*np.log(.95/.05));distance=np.abs(np.linalg.norm(mesh.vertices-[.017-.5/64,.011-.5/64,.007-.5/64],axis=1)-expected);assert np.percentile(distance,95)<1/64

def test_separated_surfaces_remain_separated():
 mesh,stats,_=reconstruct(spheres([[-.2,0,0],[.2,0,0]],.04),AdaptiveConfig(resolution=64,bounds=BOUNDS,sparse_level=.05,verify_coarse_placement=True,min_component_faces=0,taubin_iterations=0));t=topology(mesh);assert t['components']==2;assert t['boundary_edges']==0;assert t['nonmanifold_edges']==0

def test_native_cleanup_matches_original():
 v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[3,0,0],[4,0,0],[3,1,0]],float);f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3],[4,5,6]]);a,_=clean_mesh(Mesh(v,f),4,6);b=native_clean(Mesh(v,f),4,6);np.testing.assert_array_equal(a.faces,b.faces);np.testing.assert_allclose(a.vertices,b.vertices,atol=1e-12,rtol=1e-12)

def test_invalid_resolutions_rejected():
 for n in [0,15,63]:
  with pytest.raises(ValueError):AdaptiveConfig(resolution=n)

def test_irregular_gaussians_have_manifold_vertex_fans():
 rng=np.random.default_rng(294)
 p=rng.uniform(-.25,.25,(160,3));q=rng.normal(size=(160,4));q/=np.linalg.norm(q,axis=1)[:,None]
 splats=GaussianSplats(p,rng.uniform(.015,.045,(160,3)),q,rng.uniform(.03,.9,160))
 mesh,stats,_=reconstruct(splats,AdaptiveConfig(resolution=64,bounds=BOUNDS))
 assert_closed_vertex_links(mesh)
 t=topology(mesh);assert t['nonmanifold_edges']==0;assert t['boundary_edges']==0

def test_sparse_evaluation_preserves_density_and_used_support_samples():
 from splatmesh import ExtractConfig
 from splatmesh.field import build_opacity_field as build_native_field
 from splatmesh.adaptive.support import support_map
 rng=np.random.default_rng(719)
 p=rng.uniform(-.25,.25,(128,3));q=rng.normal(size=(128,4));q/=np.linalg.norm(q,axis=1)[:,None]
 s=GaussianSplats(p,rng.uniform(.01,.045,(128,3)),q,rng.uniform(.05,.9,128))
 _,_,(coarse,logs,low,vox)=reconstruct(s,AdaptiveConfig(resolution=64,bounds=BOUNDS),return_coarse=True)
 full,low2,vox2=build_native_field(s,ExtractConfig(resolution=64,device='cpu',bounds=BOUNDS))
 np.testing.assert_allclose(coarse,full[::2,::2,::2],atol=1e-6,rtol=1e-6)
 expected,_=support_map(full,low2,vox2,s);used=np.isfinite(logs);assert used.any()
 np.testing.assert_allclose(logs[used],expected[used],atol=1e-6,rtol=1e-6)


def assert_closed_vertex_links(mesh):
 links = [[] for _ in mesh.vertices]
 for a,b,c in mesh.faces:
  links[a].append((b,c));links[b].append((a,c));links[c].append((a,b))
 for edges in links:
  if not edges:continue
  adjacency = {}
  for a,b in edges:
   adjacency.setdefault(a,[]).append(b);adjacency.setdefault(b,[]).append(a)
  assert all(len(v)==2 for v in adjacency.values())
  seen=set();todo=[next(iter(adjacency))]
  while todo:
   a=todo.pop()
   if a in seen:continue
   seen.add(a);todo.extend(adjacency[a])
  assert len(seen)==len(adjacency)


def test_cancellation_before_and_between_native_stages():
 import pytest
 for stop in [.02,.4,.85]:
  def cancel(fraction):
   if fraction>=stop:raise InterruptedError('cancelled')
  with pytest.raises(InterruptedError):
   reconstruct(spheres([[0,0,0]]),AdaptiveConfig(resolution=32,bounds=BOUNDS),progress=cancel)
 # A later job still owns a valid independent native context.
 mesh,_,_=reconstruct(spheres([[0,0,0]]),AdaptiveConfig(resolution=32,bounds=BOUNDS))
 assert len(mesh.faces)>0


def test_rejects_unsupported_threshold_sampling_and_invalid_opacity():
 from splatmesh.adaptive import ThresholdConfig
 for cfg in [ThresholdConfig(neighbors=4),ThresholdConfig(stride=4)]:
  with pytest.raises(ValueError):reconstruct(spheres([[0,0,0]]),AdaptiveConfig(resolution=32),cfg)
 s=spheres([[0,0,0]]);s.opacities[0]=np.nan
 with pytest.raises(ValueError,match='opacity'):reconstruct(s,AdaptiveConfig(resolution=32))


def test_missing_or_stale_library_fails_without_runtime_compilation(monkeypatch):
 from splatmesh.adaptive import backend
 from unittest.mock import patch
 with monkeypatch.context() as m:
  m.setattr(backend,'_LIBRARY',None)
  with patch.object(backend.Path,'is_file',return_value=False), patch.object(backend.ctypes,'CDLL') as load:
   with pytest.raises(RuntimeError,match='missing'):backend.library()
   load.assert_not_called()
 with monkeypatch.context() as m:
  from types import SimpleNamespace
  m.setattr(backend,'_LIBRARY',None)
  m.setattr(backend.hashlib,'sha256',lambda _:SimpleNamespace(hexdigest=lambda:'0'*64))
  with pytest.raises(RuntimeError,match='does not match'):backend.library()
