from numba import jit, uint16, prange, uint8, int64, stencil
import numpy as np
import struct
import sys
from pathlib import Path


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


def extract_vol_from_raw(ifilename,
                         data_type,
                         nx,
                         ny,
                         nz,
                         xmin=0,
                         xmax=None,
                         ymin=0,
                         ymax=None,
                         zmin=0,
                         zmax=None,
                         lowmem=False,
                         endianess='big'):
    """Extract a sub-volume of a raw image. nx, ny, nz are the
    numbers of voxels in each direction.
    Returns a numpy array of the same type as data_type.
    
    Parameters:
    -----------
    ifilename : str
        Path to the raw file
    data_type : numpy dtype
        Data type of the voxels (e.g., np.float32, np.uint8, etc.)
    nx, ny, nz : int
        Full volume dimensions
    xmin, xmax, ymin, ymax, zmin, zmax : int, optional
        Sub-volume bounds (default: full volume)
    lowmem : bool, optional
        If True, use memory-mapped I/O for large files (default: False)
    endianess : str, optional
        Endianness of the data: 'big' or 'little' (default: 'big')
    """

    if xmax is None:
        xmax = nx
    if ymax is None:
        ymax = ny
    if zmax is None:
        zmax = nz

    # Bounds checking
    xmax = max(0, min(nx, xmax))
    ymax = max(0, min(ny, ymax))
    zmax = max(0, min(nz, zmax))

    xmin = min(nx, max(0, xmin))
    ymin = min(ny, max(0, ymin))
    zmin = min(nz, max(0, zmin))

    ofilename = "{}x{}x{}_{}".format(xmax - xmin, ymax - ymin, zmax - zmin, Path(ifilename).name)
    nbytes = np.dtype(data_type).itemsize

    if lowmem:
        raw_image = open(ifilename, 'rb')
        array = np.zeros((xmax - xmin, ymax - ymin, zmax - zmin), dtype=data_type)
        dtype_char = np.dtype(data_type).char
        endian_prefix = '<' if endianess == 'little' else '>'
        dtype = endian_prefix + str(xmax - xmin) + dtype_char

        x_offset = xmin * nbytes
        y_offset = ymin * nx * nbytes
        z_offset = zmin * nx * ny * nbytes
        for z in range(zmax - zmin):
            for y in range(ymax - ymin):
                raw_image.seek(z_offset + z * nx * ny * nbytes + y_offset + y * nx * nbytes + x_offset)
                e = struct.unpack(dtype, raw_image.read(np.dtype(data_type).itemsize * (xmax - xmin)))
                array[:, y, z] = e
        raw_image.close()

    else:
        # Use memory-mapped file for efficient reading
        raw_image = np.memmap(ifilename, dtype=data_type, order='F', mode='r', shape=(nx, ny, nz))
        array = np.array(raw_image[xmin:xmax, ymin:ymax, zmin:zmax])
        
        # Apply endianness conversion if needed
        swap_bytes = False
        if endianess == 'little' and sys.byteorder == 'big':
            swap_bytes = True
        elif endianess == 'big' and sys.byteorder == 'little':
            swap_bytes = True
        
        if swap_bytes:
            array = array.byteswap(False)
        
        raw_image._mmap.close()

    return array