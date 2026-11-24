import numpy as np
from gatecrc.core import dual_gate,internal_rank_fusion,residual_clamp_numpy
def test_or():
 assert dual_gate(.9,.1,.8,.8)
 assert dual_gate(.1,.9,.8,.8)
 assert not dual_gate(.1,.1,.8,.8)
def test_fusion():
 assert np.isclose(internal_rank_fusion([.5,.4,.3],[.5,.4,.1]),.44)
def test_clamp():
 h=np.array([[.0,2.],[2.,1.]],dtype=float);d=np.array([1.,0.]);out=residual_clamp_numpy(h,d,1.,.25)
 assert np.allclose(out,[[.25,2],[2,1]])
 assert np.array_equal(residual_clamp_numpy(h,d,1.,.25,False),h)
