"""Experimental, causal, window-local Hampel filter; never enabled in baseline v1."""
import numpy as np
VERSION = "causal_hampel_5_mad3_floor1_window_v1"
def filter_amplitude(matrix):
    values=np.asarray(matrix,dtype=np.float64)
    if values.ndim!=2 or values.shape[1]!=192 or not np.isfinite(values).all():
        raise ValueError("Expected finite N x 192 amplitude")
    result=values.copy();changed=0
    for i in range(5,len(values)):
        history=values[i-5:i]  # original history; no future samples or cross-window state
        median=np.median(history,axis=0)
        scale=np.maximum(1.4826*np.median(np.abs(history-median),axis=0),1.0)
        mask=np.abs(values[i]-median)>3*scale
        result[i,mask]=median[mask];changed+=int(mask.sum())
    return result,changed
