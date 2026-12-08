"""Production runner-up search; input errors must already be scaled."""
import ctypes
import numpy as np
from . import gaiamock as gm


def runner_up(t, psi, pf, y, error, *, c_funcs=None, P_min=10.):
    """Best and runner-up periodogram solutions searched over [P_min, 1e4] d."""
    arrays=[np.ascontiguousarray(v,dtype=np.float64) for v in (t,psi,pf,y,error)]
    if any(v.ndim!=1 or not np.all(np.isfinite(v)) for v in arrays):
        raise ValueError('Expected finite one-dimensional epoch arrays')
    if len({len(v) for v in arrays})!=1 or len(arrays[0])<13 or np.any(arrays[4]<=0):
        raise ValueError('Require aligned arrays, at least 13 epochs, and positive errors')
    lib=c_funcs if c_funcs is not None else gm.read_in_C_functions()
    fn=lib.run_astfit_periodogram_multistart_v2_runner_up
    pointer=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
    fn.argtypes=[pointer]*8+[ctypes.c_int,ctypes.c_int]
    fn.restype=None
    out=np.full(8,np.nan)
    fn(*arrays,np.array([float(P_min),0.,0.]),np.array([1e4,2*np.pi,.99]),out,len(arrays[0]),0)
    if not np.all(np.isfinite(out[:4])) or out[0]<=0:
        raise ValueError('Runner-up search returned invalid best solution')
    absent=np.all(np.isnan(out[4:7])) and np.isposinf(out[7])
    if not absent and (not np.all(np.isfinite(out[4:])) or out[4]<=0):
        raise ValueError('Runner-up search returned invalid alternative')
    return out


def gap_of(P, chi2, ru_P, ru_chi2, ru_P2, ru_chi2_2):
    """Reference gap relative to adopted orbit, including a newly found minimum."""
    best=np.minimum(chi2,ru_chi2)
    same=np.abs(np.log(ru_P/P))<=.05
    return np.where(same,ru_chi2_2-best,ru_chi2-chi2),np.where(same,ru_P2,ru_P)
