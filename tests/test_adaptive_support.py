import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from splatmesh import GaussianSplats
from splatmesh.adaptive.support import Config,GaussianSpacing,threshold_field

def source():
 rng=np.random.default_rng(51);p=np.concatenate([rng.normal([-.1,0,0],.005,(900,3)),rng.normal([.1,0,0],.025,(100,3))]);return GaussianSplats(p,np.full_like(p,.002),np.tile([1.,0,0,0],(len(p),1)),np.full(len(p),.95))

def test_sparse_region_gets_lower_level_than_dense_region():
 s=GaussianSpacing(source(),Config(power=12));levels=s.query_level(np.array([[-.1,0,0],[.1,0,0]]));assert levels[0]==.05;assert levels[1]<.001

def test_threshold_bounds_and_no_removal_of_original_occupancy():
 config=Config(power=20,minimum_level=1e-5);logs=np.random.default_rng(72).uniform(0,2,(6,6,6)).astype(np.float32);levels=threshold_field(logs,(12,12,12),config);assert levels.min()>=np.float32(config.minimum_level);assert levels.max()<=np.float32(config.level);f=np.random.default_rng(17).uniform(0,.1,levels.shape).astype(np.float32);assert np.all((f-levels)[f>=.05]>=0);assert np.all((np.zeros_like(f)-levels)<0)

def test_scale_and_rotation_do_not_change_gaussian_spacing_levels():
 sp=source();q=np.array([[-.1,0,0],[.1,0,0],[0,0,0]]);config=Config(power=12);a=GaussianSpacing(sp,config).query_level(q);R=Rotation.from_rotvec([.43,.77,.51]).as_matrix();rotated=GaussianSplats(sp.positions@R.T*7,sp.scales*7,sp.rotations,sp.opacities);b=GaussianSpacing(rotated,config).query_level(q@R.T*7);np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-11)

def test_dense_map_and_zero_power_keep_original_level():
 config=Config(power=0);levels=threshold_field(np.ones((4,4,4),np.float32),(8,8,8),config);np.testing.assert_array_equal(levels,np.float32(.05));levels=threshold_field(np.zeros((4,4,4),np.float32),(8,8,8),Config(power=20));np.testing.assert_array_equal(levels,np.float32(.05))

def test_invalid_settings_rejected():
 for kwargs in [{'minimum_level':0},{'power':-1},{'reference_percentile':101},{'power':np.nan}]:
  with pytest.raises(ValueError):Config(**kwargs)

def test_low_opacity_sparse_cluster_does_not_lower_level():
 sp=source();assert GaussianSpacing(sp).query_level(np.array([[.1,0,0]]))[0]<.001;op=sp.opacities.copy();op[900:]=.1;weak=GaussianSplats(sp.positions,sp.scales,sp.rotations,op);level=GaussianSpacing(weak).query_level(np.array([[.1,0,0]]));np.testing.assert_allclose(level,.05,rtol=0,atol=0)
