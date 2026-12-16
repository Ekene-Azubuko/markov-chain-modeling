"""New NumPy verification of the historical exact-count model; not original SageMath source."""
import json
from pathlib import Path
import numpy as np
A=np.array([[15,11,19,8,10,0],[12,9,15,9,0,3],[15,14,25,14,14,3],[7,5,16,13,0,0],[22,0,15,0,6,2],[0,5,15,0,8,2]],float)
M=A/A.sum(axis=0)
w,V=np.linalg.eig(M);pi=V[:,np.argmin(abs(w-1))].real;pi/=pi.sum()
assert np.allclose(M.sum(axis=0),1) and np.all(M@M>0)
assert np.allclose(M@pi,pi)
initial=[np.array([1,0,0,0,0,0]),np.ones(6)/6,np.array([0,0,.5,0,.5,0])]
result={'eigenvalues':w.tolist(),'stationary':pi.tolist(),'min_M_squared':float((M@M).min()),'iterations':{str(t):[(np.linalg.matrix_power(M,t)@v).tolist() for v in initial] for t in [5,10,15]}}
Path(__file__).with_name('verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
