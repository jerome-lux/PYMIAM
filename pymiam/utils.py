from numba import jit, uint16, prange, uint8, int64, stencil
import numpy as np


@jit("uint8[:,:,:](uint16[:,:,:],int64, int64)", nopython=True, fastmath=True, parallel=True, nogil=True)
def clip_and_convert_uint16_to_uint8(array, minv, maxv):

    # Clip array between minv and maxv and return a new array with dtype np.uint8

    newarray = np.zeros(array.shape, dtype=np.uint8)
    delta = float(maxv - minv)

    for z in prange(array.shape[2]):
        for y in prange(array.shape[1]):
            for x in prange(array.shape[0]):
                a = np.float64(max(min(array[x, y, z], maxv), minv))
                newarray[x, y, z] = np.rint(255.0 * (a - minv) / delta)

    return newarray
