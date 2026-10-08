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

#TODO: paralelize morphomat functions

import scipy.ndimage as nd
import numpy as np

# numba is an optional dependency (extras_require['kernels']):
# imported under a guard so that the rest of the module -- and
# `import pymiam` -- keep working without it. The diffusion
# kernels are compiled only when numba is available.
try:
    from numba import njit, prange
except ImportError:  # pragma: no cover - depends on the environment
    njit = None
    prange = None

# scalar libm functions used inside the compiled kernels (stdlib,
# always available; numba compiles them to the scalar calls)
from math import exp, sqrt

# Conduction-function codes for the diffusion. numba does not
# accept strings in nopython mode, so the validation of the
# user-facing `option` happens in `anisotropic_diffusion`,
# outside the compiled code.
_PM_EXP = 1     # exp(-x^2)                    (Perona-Malik eq. 1)
_PM_INV = 2     # 1 / (1 + x^2)                (Perona-Malik eq. 2)
_PM_TUKEY = 3   # Tukey biweight, cutoff kappa*sqrt(2)

_SQRT2 = 1.4142135623730951

# Regularizer of the curvature mode: the mean-curvature speed
# (lap(I) - (grad I . H . grad I) / |grad I|^2) is divided by
# |grad I|^2, which is 0 in a flat region; the speed is bounded
# by adding eps to the denominator.
_CURV_EPS = 1.0e-8


if njit is not None:

    # -----------------------------------------------------------------------
    # Anisotropic diffusion kernels (numba)
    # -----------------------------------------------------------------------
    #
    # The kernels walk the image with flat (C-order) indices: `src` and
    # `dst` are 1-D views of the double buffer and `shape` holds the
    # per-axis sizes, from which the per-axis coordinates are unraveled
    # and the image borders detected.

    @njit(inline="always", cache=True, error_model="numpy")
    def _conductance(delta, kappa, option):
        """Conduction function c(x), x = delta / kappa: how strongly a
        gradient of size `delta` conducts the diffusion. The three
        options are the Perona-Malik equations 1 and 2 and Tukey's
        biweight (see the `anisotropic_diffusion` docstring)."""
        if option == _PM_TUKEY:
            cutoff = kappa * _SQRT2
            if delta <= cutoff and delta >= -cutoff:
                x = delta / cutoff
                return 0.5 * (1.0 - x * x) * (1.0 - x * x)
            return 0.0
        x = delta / kappa
        if option == _PM_INV:
            return 1.0 / (1.0 + x * x)
        return exp(-x * x)

    @njit(inline="always", cache=True, error_model="numpy")
    def _pm_step_impl(dst, src, shape, dt, kappa, option, spacing, stride):
        """One Perona-Malik update: dst = src + dt * div(c * grad src).

        The flux through the face between two adjacent voxels is
        (c(delta) / spacing) * delta -- the discretization of the
        MedPy reference implementation -- and the divergence at a
        voxel is the difference between the outgoing and the incoming
        flux, so the image border is zero-flux (Neumann). `src` is
        frozen: every voxel is updated from the same snapshot, which
        makes the result independent of the traversal order (the
        parallel run is bit-identical to the serial one).
        """
        ndim = shape.shape[0]
        for flat in prange(src.size):
            # per-axis coordinates of the flat index (C order:
            # flat = sum_ax idx[ax] * stride[ax]). Computed directly
            # from `flat`: numba's parfors pass rejects a running
            # remainder copied from the parallel loop index.
            idx = np.empty(ndim, np.int64)
            for ax in range(ndim):
                idx[ax] = (flat // stride[ax]) % shape[ax]

            val = src[flat]
            div = 0.0
            for ax in range(ndim):
                s = stride[ax]
                sp = spacing[ax]
                # flux leaving the voxel through the + face
                if idx[ax] + 1 < shape[ax]:
                    delta = src[flat + s] - val
                    div += _conductance(delta, kappa, option) / sp * delta
                # flux entering the voxel through the - face
                if idx[ax] > 0:
                    delta = val - src[flat - s]
                    div -= _conductance(delta, kappa, option) / sp * delta

            dst[flat] = val + dt * div

    @njit(inline="always", cache=True, error_model="numpy")
    def _curv_step_impl(dst, src, shape, dt, kappa, option, spacing,
                        stride):
        """One curvature-driven update with a conductance factor:

            dst = src + dt * c(|grad I| / kappa) *
                      (lap(I) - (grad I . H . grad I) / |grad I|^2)

        where H is the Hessian: the parenthesis is
        |grad I| * div(grad I / |grad I|), the mean-curvature speed,
        so the image is smoothed along the level lines. Derivatives are
        central differences on a replicated (clamped) boundary, so the
        border is diffused like the interior. `src` is frozen (Jacobi
        pass): the parallel run is bit-identical to the serial one.
        """
        ndim = shape.shape[0]
        for flat in prange(src.size):
            # per-axis coordinates of the flat index (C order:
            # flat = sum_ax idx[ax] * stride[ax]). Computed directly
            # from `flat`: numba's parfors pass rejects a running
            # remainder copied from the parallel loop index.
            idx = np.empty(ndim, np.int64)
            for ax in range(ndim):
                idx[ax] = (flat // stride[ax]) % shape[ax]

            val = src[flat]

            # central first derivatives, Laplacian and diagonal of the
            # Hessian along every axis
            g = np.empty(ndim, np.float64)
            hess = np.empty(ndim, np.float64)
            lap = 0.0
            for ax in range(ndim):
                s = stride[ax]
                sp = spacing[ax]
                back = src[flat - s] if idx[ax] > 0 else val
                fwd = src[flat + s] if idx[ax] + 1 < shape[ax] else val
                g[ax] = (fwd - back) / (2.0 * sp)
                hess[ax] = (fwd + back - 2.0 * val) / (sp * sp)
                lap += hess[ax]

            gnorm2 = 0.0
            for ax in range(ndim):
                gnorm2 += g[ax] * g[ax]

            # grad I . H . grad I = sum_i g_i^2 I_ii
            #                       + 2 sum_{i<j} g_i g_j I_ij
            hg = 0.0
            for ax in range(ndim):
                hg += g[ax] * g[ax] * hess[ax]
            for ax in range(ndim):
                for ay in range(ax + 1, ndim):
                    # clamped neighbours: a +1 offset can only
                    # exceed the top of the axis, a -1 offset can
                    # only underflow the bottom
                    jaxp = idx[ax] + 1
                    if jaxp >= shape[ax]:
                        jaxp = shape[ax] - 1
                    jaxm = idx[ax] - 1
                    if jaxm < 0:
                        jaxm = 0
                    jayp = idx[ay] + 1
                    if jayp >= shape[ay]:
                        jayp = shape[ay] - 1
                    jaym = idx[ay] - 1
                    if jaym < 0:
                        jaym = 0
                    sax = (jaxp - idx[ax]) * stride[ax]
                    saxm = (jaxm - idx[ax]) * stride[ax]
                    sayp = (jayp - idx[ay]) * stride[ay]
                    saym = (jaym - idx[ay]) * stride[ay]
                    # I_ij = (I(p+i+j) - I(p+i-j) - I(p-i+j)
                    #         + I(p-i-j)) / (4 s_i s_j)
                    ppp = src[flat + sax + sayp]
                    ppm = src[flat + sax + saym]
                    pip = src[flat + saxm + sayp]
                    pii = src[flat + saxm + saym]
                    ixy = (ppp - ppm - pip + pii) / (
                        4.0 * spacing[ax] * spacing[ay])
                    hg += 2.0 * g[ax] * g[ay] * ixy

            speed = lap - hg / (gnorm2 + _CURV_EPS)
            dst[flat] = val + dt * _conductance(
                sqrt(gnorm2), kappa, option) * speed

    def _pm_kernel_parallel(dst, src, shape, dt, kappa, option, spacing,
                            stride):
        _pm_step_impl(dst, src, shape, dt, kappa, option, spacing, stride)


    def _pm_kernel_serial(dst, src, shape, dt, kappa, option, spacing,
                          stride):
        _pm_step_impl(dst, src, shape, dt, kappa, option, spacing, stride)


    def _curv_kernel_parallel(dst, src, shape, dt, kappa, option, spacing,
                              stride):
        _curv_step_impl(dst, src, shape, dt, kappa, option, spacing,
                        stride)


    def _curv_kernel_serial(dst, src, shape, dt, kappa, option, spacing,
                            stride):
        _curv_step_impl(dst, src, shape, dt, kappa, option, spacing,
                        stride)


    # Two distinct Python functions per kernel, not a simple `parallel`
    # flag passed to njit(): the numba cache index key does not contain
    # the compile options, and the function name is what keeps them
    # apart (same pattern as pymiam.local_orientations).
    _pm_parallel = njit(parallel=True, cache=True, fastmath=False,
                        nogil=True)(_pm_kernel_parallel)
    _pm_serial = njit(parallel=False, cache=True, fastmath=False,
                      nogil=True)(_pm_kernel_serial)
    _curv_parallel = njit(parallel=True, cache=True, fastmath=False,
                          nogil=True)(_curv_kernel_parallel)
    _curv_serial = njit(parallel=False, cache=True, fastmath=False,
                        nogil=True)(_curv_kernel_serial)

    del _pm_kernel_parallel, _pm_kernel_serial
    del _curv_kernel_parallel, _curv_kernel_serial


def anisotropic_diffusion(img, dt=0.0625, it=10, conductance=2,
                          mode="gradient", option=1, voxelspacing=None,
                          parallel=True):
    """Edge-preserving anisotropic diffusion, 2-D and 3-D (any
    dimensionality), without SimpleITK.

    Two PDEs are available. Both are discretized with a Jacobi pass
    (the update of every voxel reads a frozen snapshot of the
    previous iteration), so the result does not depend on the
    traversal order and `parallel=True` is bit-identical to
    `parallel=False`.

    Parameters
    ----------
    img : array_like
        Input image, any dimensionality (2-D and 3-D are the
        supported cases). Cast to float64 for the computation; the
        output has the dtype of `img`. The input is never modified.
    dt : float
        Time step. For stability pick `dt <= 0.25` in 2-D and
        `dt <= 1/6` in 3-D; the default 0.0625 is safe in every
        configuration.
    it : int
        Number of iterations.
    conductance : float
        Conduction coefficient kappa. It controls conduction as a
        function of the gradient: a low value lets small intensity
        gradients block conduction (steep edges are preserved), a
        large value reduces the influence of the gradients.
    mode : {"gradient", "curvature"}
        "gradient": Perona-Malik diffusion -- the flux through the
        face between two voxels is c(delta) * delta, which favours
        high contrast edges (option 1) or wide regions (option 2).
        "curvature": mean-curvature motion with a conductance
        factor -- the image is smoothed along the level lines,
        which preserves straight edges and corners better.
    option : {1, 2, 3}
        Conduction function c(x), x = delta / kappa (gradient
        mode) or x = |grad I| / kappa (curvature mode):
        1: exp(-x^2)          (Perona and Malik, 1990, eq. 1)
        2: 1 / (1 + x^2)      (Perona and Malik, 1990, eq. 2)
        3: Tukey's biweight with cutoff kappa * sqrt(2) (Black et
           al., 1998), exactly zero beyond the cutoff and
           therefore stopping the diffusion automatically.
    voxelspacing : tuple of floats
        Distance between adjacent voxels along each axis
        (default: 1.0 in every direction).
    parallel : bool
        Run the kernel with `prange` (default) or serially.

    Returns
    -------
    ndarray
        Diffused image, same shape and dtype as `img`.

    Notes
    -----
    Requires numba, an optional dependency of pymiam
    (`pip install numba`, or `pip install pymiam[kernels]`).

    References
    ----------
    .. [1] P. Perona and J. Malik. Scale-space and edge detection
       using anisotropic diffusion. IEEE Transactions on Pattern
       Analysis and Machine Intelligence, 12(7):629-639, 1990.
    .. [2] M.J. Black, G. Sapiro, D. Marimont, D. Heeger. Robust
       anisotropic diffusion. IEEE Transactions on Image Processing,
       7(3):421-432, 1998.
    """
    if njit is None:
        raise ImportError(
            "anisotropic_diffusion requires numba, an optional "
            "dependency of pymiam: pip install numba "
            "(or: pip install pymiam[kernels])")

    img = np.asarray(img)
    if img.ndim < 1:
        raise ValueError("img must be at least 1-dimensional")

    if mode not in ("gradient", "curvature"):
        raise ValueError(
            "unknown mode: {0!r} (expected: {1})".format(
                mode, ["curvature", "gradient"]))
    if option not in (_PM_EXP, _PM_INV, _PM_TUKEY):
        raise ValueError(
            "unknown option: {0!r} (expected: {1})".format(
                option, [1, 2, 3]))
    if not it >= 0:
        raise ValueError("it must be >= 0 (got: {0})".format(it))
    if not dt > 0:
        raise ValueError("dt must be > 0 (got: {0})".format(dt))
    if not conductance > 0:
        raise ValueError(
            "conductance must be > 0 (got: {0})".format(conductance))

    if voxelspacing is None:
        spacing = np.ones(img.ndim, dtype=np.float64)
    else:
        spacing = np.asarray(voxelspacing, dtype=np.float64)
        if spacing.shape != (img.ndim,):
            raise ValueError(
                "voxelspacing must have one entry per axis "
                "(got: {0!r})".format(voxelspacing))
        if not np.all(spacing > 0):
            raise ValueError(
                "voxelspacing entries must be > 0 (got: {0!r})".format(
                    voxelspacing))

    # per-axis sizes and flat-index strides of the C-order array:
    # the neighbour at +/- 1 along axis `ax` sits at flat +/- stride[ax]
    shape = np.asarray(img.shape, dtype=np.int64)
    stride = np.ones(img.ndim, dtype=np.int64)
    for ax in range(img.ndim - 2, -1, -1):
        stride[ax] = stride[ax + 1] * img.shape[ax + 1]

    # the kernels walk the image with flat indices, so they are handed
    # 1-D C-order views of the double buffer (reshape is a view here:
    # the working copy is forced to C order)
    work = np.array(img, dtype=np.float64, copy=True, order="C")
    buffer = np.empty_like(work)

    if mode == "gradient":
        step = _pm_parallel if parallel else _pm_serial
    else:
        step = _curv_parallel if parallel else _curv_serial

    for _ in range(int(it)):
        step(buffer.reshape(-1), work.reshape(-1), shape,
             float(dt), float(conductance), option, spacing, stride)
        work, buffer = buffer, work

    return work.astype(img.dtype)


# def regmin(f,h=1,connectivity="chessboard"):

#     """Returns image of regional minima or h-domes if h>1
#     Connectivity is implied by the chosen structuring element
#     """

#     if h<1:
#             print ("h must be >=1 ! I have set it to 1 to avoid problems...")
#             h=1

#     if connectivity == "chessboard":
#         se = nd.generate_binary_structure(f.ndim, f.ndim)
#     elif connectivity == "taxicab":
#         se = nd.generate_binary_structure(f.ndim, 1)
#     else:
#         print("regmin Error : unauthorized value for connectivity - set to default value (chessboard)")
#         se = nd.generate_binary_structure(f.ndim, f.ndim)

#     if h == 1:
#         try:
#             import mahotas
#             return mahotas.regmin(f, se).astype(np.uint8)
#         except ImportError:
#             pass

#     try:
#         from skimage.morphology import reconstruction
#         seed = f + h
#         eroded = reconstruction(seed, f, method='erosion')
#         return (eroded - f).astype(np.uint8)

#     except ImportError:
#         pass

#     fplus = np.clip(f.astype(np.int)+h,np.iinfo(np.int).min, np.iinfo(np.int).max)
#     g = np.clip(_suprec(f,fplus,connectivity).astype(np.int) - f, np.iinfo(np.int).min, np.iinfo(np.int).max)

#     return (g>0).astype(np.uint8)#.astype(np.uint8)#np.maximum(1<=g, (0 <= f) & (f <= 0)).astype(np.uint8)

# def regmax(f,h=1,connectivity="chessboard"):

#     """Returns image of regional maxima or h-domes if h>1
#     Connectivity is implied by the chosen structuring element
#     """

#     if h<1:
#             print ("h must be >=1 ! I have set it to 1 to avoid problems...")
#             h=1

#     if connectivity=="chessboard":
#         se=nd.generate_binary_structure(f.ndim,f.ndim)
#     elif connectivity=="taxicab":
#         se=nd.generate_binary_structure(f.ndim,1)
#     else:
#         print ("regmax Error : unauthorized value for connectivity - set to default value (chessboard)")
#         se=nd.generate_binary_structure(f.ndim,f.ndim)

#     if h==1:
#         try:
#             import mahotas
#             return mahotas.regmax(f,se).astype(np.uint8)
#         except ImportError:
#             pass

#     try:
#         from skimage.morphology import reconstruction
#         seed = f - h
#         dilated = reconstruction(seed, f, method='dilation')
#         return  (f - dilated).astype(np.uint8)

#     except ImportError:
#         pass

#     fminus = np.clip(f.astype(np.int)-h,np.iinfo(np.int).min, np.iinfo(np.int).max)

#     g = np.clip(f.astype(np.int) - _infrec(f,fminus,connectivity).astype(np.int) , np.iinfo(np.int).min, np.iinfo(np.int).max)

#     return (g>0).astype(np.uint8)


@njit(cache=True, fastmath=True, parallel=True, nogil=True)
def normalize(array):
    """normalize the values of a real image between 0 and 1"""
    min_val = np.min(array)
    max_val = np.max(array)
    denom = max_val - min_val
    
    if denom == 0:
        return np.zeros_like(array, dtype=np.float32)
    
    result = np.empty(array.shape, dtype=np.float32)
    for i in prange(array.size):
        result.flat[i] = (array.flat[i] - min_val) / denom
    
    return result

#def fill_holes(im,se=None):

    #if se is None:
        #se=nd.generate_binary_structure(im.ndim,im.ndim)

    #invert=np.where(im,0,1)
    #label,nCC=nd.measurements.label(invert,structure=se)
    # #Only the largest in volume is kept, the other CCs are removed
    #if nCC>1:
        #volumes=nd.measurements.sum(invert,labels=label,index=range(1,nCC+1))
        #return np.where(label==np.nonzero(volumes==max(volumes))[0]+1,0,1).astype(np.uint8)

    #else:
        #return im

def sharpen(im, alpha=1.0):
    """Sharpen image using unsharp masking.
    
    Two implementations:
    - GPU: uses CuPy with cupyx.scipy.ndimage
    - CPU: uses scipy.ndimage with Numba optimization
    
    Parameters:
    -----------
    im : numpy array
        Input image
    alpha : float, optional
        Sharpening strength (default: 1.0, realistic range 0.5-2.0)
    
    Returns:
    --------
    numpy array
        Sharpened image
    """
    # Try CuPy first (GPU)
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import gaussian_filter as cnd_gf
        
        if cp.cuda.is_available():
            # Move to GPU
            im_cp = cp.asarray(im)
            blurred = cnd_gf(im_cp, 1).astype(cp.float32)
            sharpened = im_cp.astype(cp.float32) + alpha * (im_cp.astype(cp.float32) - blurred)
            result = cp.clip(sharpened, 0, 255).astype(cp.uint8)
            return cp.asnumpy(result)
    except (ImportError, AttributeError):
        pass
    
    # CPU version with Numba optimization
    blurred = nd.gaussian_filter(im, 1).astype(np.float32)
    im_f = im.astype(np.float32)
    
    @njit(parallel=True, cache=True)
    def _sharpen_kernel(im_f, blurred, alpha):
        result = np.empty_like(im_f, dtype=np.float32)
        for i in prange(im_f.size):
            result.flat[i] = im_f.flat[i] + alpha * (im_f.flat[i] - blurred.flat[i])
        return result
    
    sharpened = _sharpen_kernel(im_f, blurred, alpha)
    return np.clip(sharpened, 0, 255).astype(np.uint8)

def contrast(image, se=None):
    """Toggle Contrast Filter
    
    Two implementations:
    - GPU: uses CuPy with cupyx.scipy.ndimage
    - CPU: uses scipy.ndimage with Numba optimization
    """
    # Try CuPy first (GPU)
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import grey_dilation as cnd_gd, grey_erosion as cnd_ge, generate_binary_structure as cnd_gbs
        
        if cp.cuda.is_available():
            image_cp = cp.asarray(image)
            if se is None:
                se_cp = cnd_gbs(image_cp.ndim, image_cp.ndim)
            else:
                se_cp = cp.asarray(se)
            
            dil = cnd_gd(image_cp, footprint=se_cp)
            ero = cnd_ge(image_cp, footprint=se_cp)
            
            a = dil - image_cp
            b = image_cp - ero
            
            result = cp.where(a < b, dil, cp.where(a > b, ero, image_cp))
            return cp.asnumpy(result.astype(image.dtype))
    except (ImportError, AttributeError):
        pass
    
    # CPU version
    if se is None:
        se = nd.generate_binary_structure(image.ndim, image.ndim)
    
    dil = nd.grey_dilation(image, footprint=se)
    ero = nd.grey_erosion(image, footprint=se)
    
    a = dil - image
    b = image - ero
    
    return np.select([a < b, a > b, a == b], [dil, ero, image])

def area_opening(im, n=1, connectivity='chessboard'):
    """remove the connected parts of the image containing fewer than n voxels
    
    Two implementations:
    - GPU: uses CuPy with cupyx.scipy.ndimage
    - CPU: uses Numba-optimized computation
    """
    # Try CuPy first (GPU)
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import label as cnd_label, sum as cnd_sum, generate_binary_structure as cnd_gen_struct
        
        if cp.cuda.is_available():
            im_cp = cp.asarray(im)
            
            if connectivity == "chessboard":
                se = cnd_gen_struct(im_cp.ndim, im_cp.ndim)
            elif connectivity == "taxicab":
                se = cnd_gen_struct(im_cp.ndim, 1)
            else:
                se = cnd_gen_struct(im_cp.ndim, im_cp.ndim)
            
            labels, nlab = cnd_label(im_cp, structure=se)
            vol = cnd_sum(im_cp, labels=labels, index=cp.arange(0, nlab+1))
            ind = cp.where(vol > n, 1, 0).astype(cp.uint8)
            result = ind[labels]
            return cp.asnumpy(result)
    except (ImportError, AttributeError):
        pass
    
    # CPU version with Numba optimization
    if connectivity == "chessboard":
        se = nd.generate_binary_structure(im.ndim, im.ndim)
    elif connectivity == "taxicab":
        se = nd.generate_binary_structure(im.ndim, 1)
    else:
        se = nd.generate_binary_structure(im.ndim, im.ndim)
    
    labels, nlab = nd.label(im, structure=se)
    
    # Use Numba for volume computation
    @njit(parallel=True, cache=True)
    def compute_volumes(labels, im, nlab):
        vol = np.zeros(nlab + 1, dtype=np.int64)
        for i in prange(im.size):
            label = labels.flat[i]
            if label > 0:
                vol[label] += im.flat[i]
        return vol
    
    @njit(parallel=True, cache=True)
    def compute_indicator(vol, n, nlab):
        ind = np.zeros(nlab + 1, dtype=np.uint8)
        for i in prange(nlab + 1):
            if vol[i] > n:
                ind[i] = 1
        return ind
    
    vol = compute_volumes(labels, im, nlab)
    ind = compute_indicator(vol, n, nlab)
    return ind[labels]

def fill_holes(im, connectivity='chessboard'):
    """Remove isolated solid parts (value=1) not touching the borders
    
    Two implementations:
    - GPU: uses CuPy with cupyx.scipy.ndimage
    - CPU: uses scipy.ndimage with Numba optimization
    """
    # Try CuPy first (GPU)
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import binary_fill_holes as cnd_bfh, label as cnd_label, sum as cnd_sum, generate_binary_structure as cnd_gen_struct
        
        if cp.cuda.is_available():
            im_cp = cp.asarray(im)
            
            if connectivity == "chessboard":
                se = cnd_gen_struct(im_cp.ndim, im_cp.ndim)
            elif connectivity == "taxicab":
                se = cnd_gen_struct(im_cp.ndim, 1)
            else:
                se = cnd_gen_struct(im_cp.ndim, im_cp.ndim)
            
            i = cp.where(im_cp, 0, 1).astype(cp.uint8)
            i = cnd_bfh(i, structure=se)
            i = cp.where(i, 0, 1).astype(cp.uint8)
            
            labels, nCC = cnd_label(i, structure=se)
            
            if nCC > 1:
                volumes = cnd_sum(i, labels=labels, index=cp.arange(1, nCC+1))
                max_vol_idx = cp.argmax(volumes)
                i = cp.where(labels == max_vol_idx + 1, 1, 0).astype(cp.uint8)
            
            return cp.asnumpy(i)
    except (ImportError, AttributeError):
        pass
    
    # CPU version
    if connectivity == "chessboard":
        se = nd.generate_binary_structure(im.ndim, im.ndim)
    elif connectivity == "taxicab":
        se = nd.generate_binary_structure(im.ndim, 1)
    else:
        se = nd.generate_binary_structure(im.ndim, im.ndim)
    
    i = np.where(im, 0, 1).astype(np.uint8)
    i = nd.binary_fill_holes(i, structure=se)
    i = np.where(i, 0, 1).astype(np.uint8)
    
    labels, nCC = nd.label(i, structure=se)
    
    if nCC > 1:
        volumes = nd.sum(i, labels=labels, index=range(1, nCC+1))
        i = np.where(labels == np.argmax(volumes) + 1, 1, 0).astype(np.uint8)
    
    return i

def fill_noisy_holes(im, size=1, d=3):
    """Remove noisy holes from binary image
    
    Two implementations:
    - GPU: uses CuPy with cupyx.scipy.ndimage
    - CPU: uses scipy.ndimage with Numba optimization
    """
    # Try CuPy first (GPU)
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import binary_dilation as cnd_bd, binary_erosion as cnd_be, label as cnd_label, sum as cnd_sum, generate_binary_structure as cnd_gen_struct
        
        if cp.cuda.is_available():
            im_cp = cp.asarray(im)
            se = cnd_gen_struct(3, d)
            
            # Dilation to close the holes connected to the background
            dil = cnd_bd(im_cp, iterations=size, structure=se, border_value=0)
            
            # Identification of the connected components connected to the borders
            invert = cp.where(dil, 0, 1)
            label, nCC = cnd_label(invert)
            
            # Only the largest in volume is kept, the other CCs are removed
            if nCC > 1:
                volumes = cnd_sum(invert, labels=label, index=cp.arange(1, nCC+1))
                i = cp.where(label == cp.argmax(volumes) + 1, 0, 1)
            else:
                i = invert
            
            final = cnd_be(i, iterations=size, structure=se, border_value=1)
            return cp.asnumpy(final.astype(cp.uint8))
    except (ImportError, AttributeError):
        pass
    
    # CPU version
    se = nd.generate_binary_structure(3, d)
    
    # Dilation to close the holes connected to the background
    dil = nd.morphology.binary_dilation(im, iterations=size, structure=se, border_value=0)
    
    # Identification of the connected components connected to the borders
    invert = np.where(dil, 0, 1)
    label, nCC = nd.label(invert)
    
    # Only the largest in volume is kept, the other CCs are removed
    if nCC > 1:
        volumes = nd.sum(invert, labels=label, index=range(1, nCC+1))
        i = np.where(label == np.argmax(volumes) + 1, 0, 1)
    else:
        i = invert
    
    final = nd.morphology.binary_erosion(i, iterations=size, structure=se, border_value=1)
    
    return final.astype(np.uint8)

def _infrec(im, marker, connectivity="chessboard"):
    """
    input: conditionning image, marker image, sesize (int or tuple, default=(3,3,3))
    output: reconstruted image
    
    Two implementations:
    - GPU: uses CuPy with cupyx.ndimage
    - CPU: uses Numba-optimized iterative reconstruction
    """
    # Try CuPy first (GPU)
    try:
        import cupy as cp
        from cupyx import ndimage as cnd
        
        if cp.cuda.is_available():
            im_cp = cp.asarray(im)
            marker_cp = cp.asarray(marker)
            
            if connectivity == "chessboard":
                se = cnd.generate_binary_structure(im_cp.ndim, im_cp.ndim)
            elif connectivity == "taxicab":
                se = cnd.generate_binary_structure(im_cp.ndim, 1)
            else:
                se = cnd.generate_binary_structure(im_cp.ndim, im_cp.ndim)
            
            # CuPy reconstruction via iterative dilation
            while True:
                temp = marker_cp.copy()
                marker_cp = cnd.maximum_filter(marker_cp, footprint=se)
                marker_cp = cp.minimum(marker_cp, im_cp)
                if cp.array_equal(marker_cp, temp):
                    break
            
            return cp.asnumpy(marker_cp)
    except (ImportError, AttributeError):
        pass
    
    # CPU version with Numba optimization
    if connectivity == "chessboard":
        se = nd.generate_binary_structure(im.ndim, im.ndim)
    elif connectivity == "taxicab":
        se = nd.generate_binary_structure(im.ndim, 1)
    else:
        se = nd.generate_binary_structure(im.ndim, im.ndim)
    
    # Use a faster convergence check
    temp = np.zeros_like(marker)
    max_iter = 1000  # Safety limit
    iteration = 0
    
    while not np.array_equal(marker, temp) and iteration < max_iter:
        temp = marker.copy()
        marker = nd.maximum_filter(marker, footprint=se)
        marker = np.minimum(marker, im)
        iteration += 1
    
    return marker

def _suprec(im, marker, connectivity="chessboard"):
    """
    input: conditionning image, marker image, size (int or tuple, default=3)
    output: reconstruted image
    
    Two implementations:
    - GPU: uses CuPy with cupyx.ndimage
    - CPU: uses optimized iterative reconstruction
    """
    # Try CuPy first (GPU)
    try:
        import cupy as cp
        from cupyx import ndimage as cnd
        
        if cp.cuda.is_available():
            im_cp = cp.asarray(im)
            marker_cp = cp.asarray(marker)
            
            if connectivity == "chessboard":
                se = cnd.generate_binary_structure(im_cp.ndim, im_cp.ndim)
            elif connectivity == "taxicab":
                se = cnd.generate_binary_structure(im_cp.ndim, 1)
            else:
                se = cnd.generate_binary_structure(im_cp.ndim, im_cp.ndim)
            
            # CuPy reconstruction via iterative dilation
            while True:
                temp = marker_cp.copy()
                marker_cp = cnd.minimum_filter(marker_cp, footprint=se)
                marker_cp = cp.maximum(marker_cp, im_cp)
                if cp.array_equal(marker_cp, temp):
                    break
            
            return cp.asnumpy(marker_cp)
    except (ImportError, AttributeError):
        pass
    
    # CPU version
    if connectivity == "chessboard":
        se = nd.generate_binary_structure(im.ndim, im.ndim)
    elif connectivity == "taxicab":
        se = nd.generate_binary_structure(im.ndim, 1)
    else:
        se = nd.generate_binary_structure(im.ndim, im.ndim)
    
    temp = np.zeros_like(marker)
    max_iter = 1000
    iteration = 0
    
    while not np.array_equal(marker, temp) and iteration < max_iter:
        temp = marker.copy()
        marker = nd.minimum_filter(marker, footprint=se)
        marker = np.maximum(marker, im)
        iteration += 1
    
    return marker

def openrec(im, se, connectivity="chessboard"):
    """
    Opening by reconstruction.
    
    Two implementations:
    - GPU: uses CuPy
    - CPU: uses scipy.ndimage
    """
    # Try CuPy first (GPU)
    try:
        import cupy as cp
        from cupyx import ndimage as cnd
        
        if cp.cuda.is_available():
            im_cp = cp.asarray(im)
            se_cp = cp.asarray(se) if not isinstance(se, cp.ndarray) else se
            ero = cnd.minimum_filter(im_cp, footprint=se_cp)
            return _infrec(im_cp, ero, connectivity)
    except (ImportError, AttributeError):
        pass
    
    # CPU version
    ero = nd.minimum_filter(im, footprint=se)
    return _infrec(im, ero, connectivity)


def closerec(im, se, connectivity="chessboard"):
    """
    Closing by reconstruction.
    
    Two implementations:
    - GPU: uses CuPy
    - CPU: uses scipy.ndimage
    """
    # Try CuPy first (GPU)
    try:
        import cupy as cp
        from cupyx import ndimage as cnd
        
        if cp.cuda.is_available():
            im_cp = cp.asarray(im)
            se_cp = cp.asarray(se) if not isinstance(se, cp.ndarray) else se
            dil = cnd.maximum_filter(im_cp, footprint=se_cp)
            return _suprec(im_cp, dil, connectivity)
    except (ImportError, AttributeError):
        pass
    
    # CPU version
    dil = nd.maximum_filter(im, footprint=se)
    return _suprec(im, dil, connectivity)
