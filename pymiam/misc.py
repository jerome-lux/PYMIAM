# -*- coding: utf-8 -*-
#
#       untitled.py
#
#       Copyright 2011 jlux <jlux@tohubohus>
#
#       This program is free software; you can redistribute it and/or modify
#       it under the terms of the GNU General Public License as published by
#       the Free Software Foundation; either version 2 of the License, or
#       (at your option) any later version.
#
#       This program is distributed in the hope that it will be useful,
#       but WITHOUT ANY WARRANTY; without even the implied warranty of
#       MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#       GNU General Public License for more details.
#
#       You should have received a copy of the GNU General Public License
#       along with this program; if not, write to the Free Software
#       Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston,
#       MA 02110-1301, USA.

import numpy as np
import struct
from pathlib import Path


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
                         lowmem=False):
    """Extract a sub-volume of a raw image. nx, ny, nz are the
    numbers of voxels in each direction.
    Returns a numpy array of the same type as data_type"""

    if xmax is None:
        xmax = nx
    if ymax is None:
        ymax = ny
    if zmax is None:
        zmax = nz

    #Bounds checking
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
        dtype = '>' + str(xmax - xmin) + np.dtype(data_type).char

        x_offset = xmin * nbytes
        y_offset = ymin * nx * nbytes
        z_offset = zmin * nx * ny * nbytes  # slices to skip
        # before the start of the read
        for z in range(zmax - zmin):
            for y in range(ymax - ymin):
                raw_image.seek(z_offset + z * nx * ny * nbytes + y_offset + y * nx * nbytes + x_offset)
                e = struct.unpack(dtype, raw_image.read(np.dtype(data_type).itemsize * (xmax - xmin)))
                #for x in xrange(xmax-xmin):
                #e=struct.unpack(">"+np.dtype(data_type).char,raw_image.read(np.dtype(data_type).itemsize))
                array[:, y, z] = e

    else:
        raw_image = np.memmap(ifilename, dtype=data_type, order='F', mode='r', shape=(nx, ny, nz))
        array = np.array(raw_image[xmin:xmax, ymin:ymax, zmin:zmax])

    return array
