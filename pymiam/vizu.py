# -*- coding: utf-8 -*-
#
#       sans titre.py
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
import ipywidgets as ipyw
import matplotlib.pyplot as plt
#~ from traits.api import HasTraits, Instance, Property, Enum
#~ from tvtk.pyface.scene_editor import SceneEditor
#~ from mayavi.core.ui.engine_view import EngineView
#~ from mayavi.tools.mlab_scene_model import MlabSceneModel

import os
os.environ['ETS_TOOLKIT'] = 'qt4'

#Local import
from .io import vtk_file_to_numpy

"""Collection de fonctions utiles pour la visualisation, la conversion et le filtrage d'images VTK, itk et sous forme de numpy array"""



def view_vectors(x,y,z):

    from mayavi import mlab
    mlab.figure(bgcolor=(1,1,1),size=(600,600))

    vec=mlab.pipeline.vector_scatter(x,y,z)
    vectors=mlab.pipeline.glyph(vec,mode='2darrow',scale_mode='vector',scale_factor=5,line_width=2)
    vectors.glyph.color_mode='color_by_vector'

    mlab.outline(color=(0,0,0))
    mlab.show()


def view_file(vtkfile, mode='plane',low_t=1,high_t=None):
    view(vtk_file_to_numpy(vtkfile),mode,low_t,high_t)


def view(data, mode='plane',low_t=1,high_t=None,colormap='black-white'):

    """Création du pipeline à partir de l'image data (permet de visualiser en mode interactif sous ipython) """

    from mayavi import mlab

    mlab.figure(bgcolor=(1,1,1))

    if mode=='plane' and len(data.shape)>2:
        scalars=mlab.pipeline.scalar_field(data)
        #~ engine.add_source(scalars)

        x=mlab.pipeline.image_plane_widget(scalars,plane_orientation='x_axes',slice_index=0,colormap=colormap)
        y=mlab.pipeline.image_plane_widget(scalars,plane_orientation='y_axes',slice_index=0,colormap=colormap)
        z=mlab.pipeline.image_plane_widget(scalars,plane_orientation='z_axes',slice_index=0,colormap=colormap)
        #engine.add_module(x)
        #engine.add_module(y)
        #engine.add_module(z)

    elif mode=='plane' and len(data.shape)<3:
        scalars=mlab.pipeline.scalar_field(data)
        #~ engine.add_source(scalars)
        mlab.pipeline.surface(scalars)

    elif mode=='volume':
        if len(data.shape)==3:
            scalars=mlab.pipeline.scalar_field(data)
            #~ engine.add_source(scalars)

            #mlab.contour3d(scalars,contours=10)
            vol=mlab.pipeline.volume(scalars)
            from tvtk.util.ctf import PiecewiseFunction
            #Par défaut on impoise un gradient d'opacité entre le min et le max de l'image.
            otf = PiecewiseFunction()
            otf.add_point(data.min(), 0)
            otf.add_point(data.max(),1)
            vol._otf = otf
            vol._volume_property.set_scalar_opacity(otf)

            #engine.add_module(vol)

        elif len(data.shape)<3:
            #mlab.imshow(data) Does not work in Mint Nadia - 14.05.2013
            scalars=mlab.pipeline.scalar_field(data)
            #~ engine.add_source(scalars)
            mlab.pipeline.surface(scalars)

    elif mode=='cube':
        scalars=mlab.pipeline.scalar_field(data)
        #~ engine.add_source(scalars)
        #Threshold nécessaire sinon tous les pixels vont être rendus...
        if high_t:
            t=mlab.pipeline.threshold(scalars,low=low_t,up=high_t)
        else:
            t=mlab.pipeline.threshold(scalars,low=low_t)
        t.filter_type = 'points'
        vol=mlab.pipeline.glyph(t,mode='cube',scale_mode='none')
        #source1.add_filter(t)
        #engine.add_module(vol)

    elif mode=='cube2':
        import scipy.ndimage as nd
        distimg=nd.distance_transform_cdt(data,metric='taxicab')
        distimg[:,:,0]=1;distimg[:,:,-1]=1;distimg[:,-1,:]=1
        distimg[:,0,:]=1;distimg[-1,:,:]=1;distimg[0,:,:]=1

        scalars=mlab.pipeline.scalar_field(np.where(distimg==1,data,0))
        #~ engine.add_source(scalars)
        t=mlab.pipeline.threshold(scalars,low=low_t)
        t.filter_type = 'points'
        vol=mlab.pipeline.glyph(t,mode='cube',scale_mode='none')

    elif mode=='iso':
        scalars=mlab.pipeline.scalar_field(data)
        #~ engine.add_source(scalars)
        if high_t==None:
            iso=mlab.pipeline.iso_surface(scalars,contours=[float(data.max())/2.0])
        else:
            iso=mlab.pipeline.iso_surface(scalars,contours=[high_t])

    mlab.outline(color=(0,0,0))
    mlab.show()
    #~ return engine

def create_engine():

    from mayavi.core.api import Engine
    from mayavi import mlab
    engine = Engine()
    engine.start()
    mlab.figure(bgcolor=(1,1,1),engine=engine,size=(600,600))
    return engine


class ImageSliceViewer3D:
    """
    ImageSliceViewer3D is for viewing volumetric image slices in jupyter or
    ipython notebooks.

    User can interactively change the slice plane selection for the image and
    the slice plane being viewed.

    Argumentss:
    Volume = 3D input image
    figsize = default(8,8), to set the size of the figure
    cmap = default('plasma'), string for the matplotlib colormap. You can find
    more matplotlib colormaps on the following link:
    https://matplotlib.org/users/colormaps.html

    """

    def __init__(self, volume, figsize=(8,8), cmap='plasma',vmin=None,vmax=None):
        self.volume = volume
        self.figsize = figsize
        self.cmap = cmap
        self.v = [np.min(volume), np.max(volume)]
        if vmin is not None:
            self.v[0] = vmin
        if vmax is not None:
            self.v[1] = vmax

        # Call to select slice plane
        ipyw.interact(self.view_selection, view=ipyw.RadioButtons(
            options=['x-y','y-z', 'z-x'], value='x-y',
            description='Slice plane selection:', disabled=False,
            style={'description_width': 'initial'}))

    def view_selection(self, view):
        # Transpose the volume to orient according to the slice plane selection
        orient = {"y-z":[1,2,0], "z-x":[2,0,1], "x-y": [0,1,2]}
        self.vol = np.transpose(self.volume, orient[view])
        maxZ = self.vol.shape[2] - 1

        # Call to view a slice within the selected slice plane
        ipyw.interact(self.plot_slice,
                      z=ipyw.IntSlider(min=0, max=maxZ, step=1, continuous_update=False,
                                       description='Image Slice:'))

    def plot_slice(self, z):
        # Plot slice for the given plane and slice
        self.fig = plt.figure(figsize=self.figsize)
        plt.imshow(self.vol[:, :, z], cmap=plt.get_cmap(self.cmap),
                   vmin=self.v[0], vmax=self.v[1])
