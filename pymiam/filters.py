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

def anisotropic_diffusion(img,dt=0.0625,it=10,conductance=2,mode="gradient"):

    """Perform it iteration of anisotropic diffusion with time step dt"""

    import SimpleITK as sitk
    data_type = img.dtype
    itk_img = sitk.GetImageFromArray(img.astype(np.float32))

    if mode == "curvature":
        img=sitk.GetArrayFromImage(sitk.CurvatureAnisotropicDiffusion(itk_img,timeStep=dt,numberOfIterations=it,conductanceParameter=conductance))
    else:
        img=sitk.GetArrayFromImage(sitk.GradientAnisotropicDiffusion(itk_img,timeStep=dt,numberOfIterations=it,conductanceParameter=conductance))

    return img.astype(data_type)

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


def normalize(array):
    """normalize the values of a real image between 0 and 1"""
    array=(array-np.min(array))/(np.max(array)-np.min(array))
    return array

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

def sharpen(im, alpha=30):

    blurred = nd.gaussian_filter(im, 1).astype(np.float32)

    sharpened = im + alpha * (im - blurred)

    return sharpened.clip(0,255).astype(np.uint8)

def contrast(image,se=None):

    """Toggle Contrast Filter"""

    if se is None:
        se=nd.generate_binary_structure(image.ndim,image.ndim)

    dil=nd.grey_dilation(image,footprint=se)
    ero=nd.grey_erosion(image,footprint=se)

    a=dil-image
    b=image-ero
    return np.select([a<b,a>b,a==b],[dil,ero,image])

def area_opening(im,n=1,connectivity='chessboard'):

    """remove the connected parts of the image containing
    fewer than n voxels"""
    if connectivity=="chessboard":
            se=nd.generate_binary_structure(im.ndim,im.ndim)
    elif connectivity=="taxicab":
            se=nd.generate_binary_structure(im.ndim,1)
    else:
            print ("regmax Error : unauthorized value for connectivity - set to default value (chessboard)")
            se=nd.generate_binary_structure(im.ndim,im.ndim)

    labels,nlab=nd.measurements.label(im,structure=se)
    vol=nd.measurements.sum(im,labels=labels,index=range(0,nlab+1))
    ind=np.where(vol>n,1,0).astype(np.uint8)
    return ind[labels]

def fill_holes(im,connectivity='chessboard'):

    # Remove isolated solid parts (value=1) not touching
    # the borders

    if connectivity=="chessboard":
            se=nd.generate_binary_structure(im.ndim,im.ndim)
    elif connectivity=="taxicab":
            se=nd.generate_binary_structure(im.ndim,1)
    else:
            print ("fill holes Error : unauthorized value for connectivity - set to default value (chessboard)")
            se=nd.generate_binary_structure(im.ndim,im.ndim)

    i=np.where(im,0,1).astype(np.uint8)
    i=nd.binary_fill_holes(i,structure=se)
    i=np.where(i,0,1).astype(np.uint8)

    labels,nCC=nd.measurements.label(i,structure=se)

    if nCC>1:
        volumes=nd.measurements.sum(i,labels=labels,index=range(1,nCC+1))
        i=np.where(labels==np.nonzero(volumes==max(volumes))[0]+1,1,0).astype(np.uint8)

    return i

def fill_noisy_holes(im,size=1,d=3):

    # Dilation to close the holes connected to the background
    dil=nd.morphology.binary_dilation(im,iterations=size,structure=nd.generate_binary_structure(3, d),border_value=0)
    # Identification of the connected components connected to
    # the borders
    invert=np.where(dil,0,1)
    label,nCC=nd.measurements.label(invert)
    # Only the largest in volume is kept, the other CCs are
    # removed
    if nCC>1:
        volumes=nd.measurements.sum(invert,labels=label,index=range(1,nCC+1))
        i=np.where(label==np.nonzero(volumes==max(volumes))[0]+1,0,1)

    final=nd.morphology.binary_erosion(i,iterations=size,structure=nd.generate_binary_structure(3, d),border_value=1)
    # Opening to remove the noise
    #final=nd.morphology.binary_opening(closed,structure=nd.iterate_structure(nd.generate_binary_structure(3, 3),1))

    return final.astype(np.uint8)

def _infrec(im, marker,connectivity="chessboard"):

    """
    input: conditionning image, marker image, sesize (int or tuple, default=(3,3,3))
    output: reconstruted image
    """
    if connectivity=="chessboard":
        se=nd.generate_binary_structure(im.ndim,im.ndim)
    elif connectivity=="taxicab":
        se=nd.generate_binary_structure(im.ndim,1)
    else:
        print ("infrec Error: unauthorized value for connectivity - set to default value (chessboard)")
        se=nd.generate_binary_structure(im.ndim,im.ndim)

    temp=np.zeros_like(marker)

    while not np.array_equal(marker,temp):
        temp=marker
        marker=nd.maximum_filter(marker,footprint=se)
        marker=np.minimum(marker,im)

    return marker

def _suprec(im, marker, connectivity="chessboard"):

    """
    input: conditionning image, marker image, size (int or tuple, default=3)
    output: reconstruted image

    """
    if connectivity=="chessboard":
        se=nd.generate_binary_structure(im.ndim,im.ndim)
    elif connectivity=="taxicab":
        se=nd.generate_binary_structure(im.ndim,1)
    else:
        print ("suprec Error: unauthorized value for connectivity - set to default value (chessboard)")
        se=nd.generate_binary_structure(im.ndim,im.ndim)

    temp=np.zeros_like(marker)

    while not np.array_equal(marker,temp):
        temp=marker
        marker=nd.minimum_filter(marker,footprint=se)
        marker=np.maximum(marker,im)

    return marker

def openrec(im,se,connectivity="chessboard"):

    ero=nd.minimum_filter(im,footprint=se)
    return _infrec(im, ero,connectivity)

def closerec(im,se,connectivity="chessboard"):

    dil=nd.maximum_filter(im,footprint=se)
    return _suprec(im,dil,connectivity)
