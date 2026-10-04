# -*- coding: utf-8 -*-
#
#
#       Copyright 2017 jlux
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


from __future__ import division

import scipy.ndimage as nd
import numpy as np
import multiprocessing
from functools import partial
import time
from weave import inline
from weave import converters
import logging
from numpy.linalg import norm
import ctypes


pi=np.pi
NCPU = multiprocessing.cpu_count()

def compute_half_chords(coords,img,vectors,half_chords,limit=0.):


    code="""
      int counter,nstep,i,j,k,l,end,s;
      float l1,l2;
      std::valarray<float> d(3),stepsize(3),p(3),temp(3),origin(3);
      std::valarray<int> sign(2),dist(2),bc(2);
      counter=-1;
      sign[0]=1;sign[1]=-1;

      if (limit==0.) {
        for (j=0;j<3;j++){
        if (Nimg[j]>limit){
          limit=Nimg[j];
          }
        }
      }

      for (j=0;j<Ncoords[0];j++){
        origin[j]=(float)coords(j);
      }


      for (k=0;k<Nvectors[0];k++){
        counter+=1;
        for (j=0;j<3;j++){
          d[j]=vectors(k,j)*float(limit);
        }
        nstep=round(std::abs(d).max());
        dist=0;
        bc=0;   //indique si l'on rencontre les bords de l'image

        for (l=0;l<2;l++){
          d*=sign[l];
          stepsize=d/((float) nstep);
          p=origin;
          temp=origin;
          end=0;
          for (s = 0 ; s < nstep ; s++){
            for (i=0;i<3;i++){
              p[i]+=stepsize[i];
            }
            if (img(int(p[0]),int(p[1]),int(p[2]))<1){
              end=1;
              l1=0;
              l2=0;
              for (i=0;i<3;i++){
                l1 += (temp[i]-origin[i])*(temp[i]-origin[i]);
                l2 += (p[i]-temp[i])*(p[i]-temp[i]);
              }
              dist[l]=sqrt(l1) + sqrt(l2)/2;
              if (int(p[0]) == 0 || int(p[0]) == Nimg[0]-1 || int(p[0]) == 0 || int(p[1]) == Nimg[1]-1 || int(p[2]) == 0 || int(p[2]) == Nimg[2]-1) {
                bc[l] = 1;
              }
              break;
            }
            for (i=0;i<3;i++){
                temp[i]=p[i];
            }
          }
          //Si on atteint la limite avant de sortir de l'objet
          if (end==0){
            //std::cout << "Limite "<< nstep <<" atteinte "<< origin[0] <<","<< origin[1] <<","<< origin[2] << std::endl;
            l1=0;
            for (i=0;i<3;i++){
                l1 += (temp[i]-origin[i])*(temp[i]-origin[i]);
            }
            dist[l]=sqrt(l1) ;
          }
        } //Boucle sur les deux directions opposées

        for (j=0;j<3;j++){

            //if (bc[0] == 1 && bc[1] == 0 ){
            //    dist[0] = std::max(dist[0],dist[1]);
            //}else if (bc[0] == 0 && bc[1] == 1 ){
            //    dist[1] = std::max(dist[0],dist[1]);
            //}else if (bc[0] == 1 && bc[1] == 1 ){
            //    dist[0] = std::max(dist[0],dist[1]);
            //    dist[1] = dist[0];
            //}

            half_chords(counter,j)=vectors(k,j)*(dist[0]+dist[1])/2.;
        }
      } // Boucle sur l'ensemble des vecteurs

    """

    c=coords
    coords=np.asarray(coords,dtype=np.uint16)
    inline(code,['vectors','coords','img','half_chords','limit'],
          headers=["<cmath>","<valarray>"],type_converters=converters.blitz,extra_compile_args =['-O3 -w'])

    return half_chords

def compute_local_dir(coords,vectors,half_chords,radius,rank,limit=0.,avg = 1):

    """Compute one of the 3 eigenvector of the inertia matrix builded from the half-chords lengths distributions"""

    global x
    global y
    global z
    global scalars
    global shared_img

    half_chords = compute_half_chords(coords,shared_img,vectors,half_chords,limit)
    half_chords[len(vectors):]=-half_chords[:len(vectors)]
    eigenval,eigenvec=orientation_tensor(half_chords)
    vec = eigenvec[:,rank].astype(np.float64)

    #import warnings
    #warnings.filterwarnings('error')
    #np.seterr(all='warn')

    if radius == 'max':
        l1,l2 = compute_segment_length(shared_img,eigenvec[:,1],coords)
        d = (l1+l2)/2.
    elif radius == 'min':
        l1,l2 = compute_segment_length(shared_img,eigenvec[:,0],coords)
        d = (l1+l2)/2.
    elif radius == 'length':
        l1,l2 = compute_segment_length(shared_img,eigenvec[:,2],coords)
        d = (l1+l2)/2.
    elif radius == 'eigenval':
        d = eigenval[rank]
    elif radius == 'anisotropy':
        d = (eigenval[2]-eigenval[1])/(eigenval[2]+eigenval[1])
    elif radius == 'average':
        v = eigenvec[:,2].astype(np.float64)
        r = [ norm(half_chords[i,:]) * np.abs(np.sin(np.arccos( min(np.abs(np.dot(v,vectors[i])),1) ))) for i in xrange(len(vectors))]
        r.sort()
        #print r[:len(vectors)//2]
        if avg is None: #Trimmed mean as in altendorf et al. 2012
            avg = len(r)//4
        midpoint = len(r)//2
        d = np.array(r[midpoint-avg:midpoint+avg]).mean()
        while d == 0:
            midpoint+=1
            d = np.array(r[midpoint-avg:midpoint+avg]).mean()

    x[coords] = vec[0]
    y[coords] = vec[1]
    z[coords] = vec[2]
    
    if radius in ['max','min','length','eigenval','anisotropy','average']:
        scalars[coords] = d

def local_smooth(c,vectors=None,half_chords=None,smoothsize=1,radius_mode='no',avg=1):

    global x
    global y
    global z
    global scalars
    global shared_img

    #Plus pertinent que de recalculer le tenseur d'orientation local...

    c_code = """

    float norm;
    int i,j,k;

    for (i = (int)c[0]-smoothsize; i < (int)c[0] + smoothsize + 1; i++){
        for (j = (int)c[1]-smoothsize; j < (int)c[1] + smoothsize + 1; j++){
            for (k = (int)c[2]-smoothsize; k < (int)c[2] + smoothsize + 1; k++){
                if (i >= 0 && j >= 0 && k >=0 && i < Nx(0) && j < Nx(1) && k < Nx(2)){
                    if (shared_img(i,j,k) != 0){
                        v(0) = x(i,j,k);
                        v(1) = y(i,j,k);
                        v(2) = z(i,j,k);
                        //printf("%f,%f,%f",v(0),v(1),v(2));
                        norm = std::sqrt(std::pow(vavg(0),2)+std::pow(vavg(1),2)+std::pow(vavg(2),2));
                        //norm2 = std::sqrt(std::pow(v(0),2)+std::pow(v(1),2)+std::pow(v(2),2));
                        if (norm>0){
                            if (v(0)*vavg(0) + v(1)*vavg(1) + v(2)*vavg(2) >=0){
                                vavg(0) += v(0);
                                vavg(1) += v(1);
                                vavg(2) += v(2);
                            }else{
                                vavg(0) -= v(0);
                                vavg(1) -= v(1);
                                vavg(2) -= v(2);
                            }

                        }else{
                            vavg(0) += v(0);
                            vavg(1) += v(1);
                            vavg(2) += v(2);
                        }
                    }
                }
            }
        }
    }
    //std::cout<<vavg<<std::endl;
    """
    vavg = np.zeros(3)
    v = np.zeros(3)
    inline(c_code,['vavg','c','x','y','z','v','smoothsize','shared_img'],type_converters=converters.blitz,extra_compile_args =['-O3 -w'])

    vec = vavg/norm(vavg)

    if radius_mode=='maxlength':
        dist=max(compute_segment_length(shared_img,vec,c))
    elif radius_mode=='minlength':
        dist=min(compute_segment_length(shared_img,vec,c))
    elif radius_mode=='length':
        l1,l2=compute_segment_length(shared_img,vec,c)
        dist=(l1+l2)/2.
    elif radius_mode=='radius':
        half_chords = compute_half_chords(c,shared_img,vectors,half_chords,limit=float(2*max(shared_img.shape)))
        r = [ norm(half_chords[i,:]) * np.abs(np.sin(np.arccos( min(np.abs(np.dot(vec,vectors[i])),1) ))) for i in xrange(len(vectors))]
        r.sort()
        if avg is None: #Trimmed mean as in altedorf et al. 2012
            avg = len(r)//4
        midpoint = len(r)//2
        dist = np.array(r[midpoint-avg:midpoint+avg]).mean()
        while dist == 0:
            midpoint+=1
            dist = np.array(r[midpoint-avg:midpoint+avg]).mean()


    #vec = vec.astype(np.float32)

    x[c] = vec[0]
    y[c] = vec[1]
    z[c] = vec[2]
    if radius_mode in ['maxlength','minlength','length','radius']:
        scalars[c] = dist

    #return c[0],c[1],c[2],vec[0],vec[1],vec[2],dist


def shared_array(shape,ctype=ctypes.c_double):
    """
    Form a shared memory numpy array.

    http://stackoverflow.com/questions/5549190/is-shared-readonly-data-copied-to-different-processes-for-python-multiprocessing
    """

    shared_array_base = multiprocessing.Array(ctype, np.array(shape).prod())
    shared_array = np.ctypeslib.as_array(shared_array_base.get_obj())
    shared_array = shared_array.reshape(*shape)

    return shared_array


def orientation_tensor(data):

    """Compute the local orientation tensor from the N vectors contained in data (shape Nx3)
    The local orientation tensor is defined by (1/N)sum(v_i x v_j), where x means the outer product between each vectors v_i i=1, N

    Input:
        list of 3-tuples or array of shape Nx3
    Returns:
        eigenvalues : array of shape (3)
        eigenvectors :array of shape (3,3)
        (sorted in increasing order)

    """
    data = np.array(data)
    I11 = (data[:,0]**2).sum()
    I22 = (data[:,1]**2).sum()
    I33 = (data[:,2]**2).sum()
    I12 = (data[:,0]*data[:,1]).sum()
    I13 = (data[:,0]*data[:,2]).sum()
    I23 = (data[:,1]*data[:,2]).sum()

    M=np.array([[I11,I12,I13],[I12,I22,I23],[I13,I23,I33]])/float(data.shape[0])

    eigenval,eigenvec=np.linalg.eig(M)
    idx=eigenval.argsort()
    return eigenval[idx],eigenvec[:,idx]

def directions_endpoints(n):

    """retourne les vecteurs directeurs correspondant à une discrétisation homogène de l'espace selon 2*n+1 directions selon les 3 axes """

    endpoints=[]

    for i in xrange(0,2*n+1):
        for j in xrange(0,2*n+1):
            xi=round(angle_projection(i,n),2)
            xj=round(angle_projection(j,n),2)

            #Face z=1
            endpoints.append((xi,xj,1))
            #Moitié du contour de la face z=0
            if (i==2*n) :
                endpoints.append((xi,xj,0))
            if (j==2*n and i>0 and i<2*n) :
                endpoints.append((xi,xj,0))
            #Faces x=+/-1 & y=+/-1
            if j>n and j<2*n:
                endpoints.append((1,xi,xj))
                endpoints.append((-1,xi,xj))
                if i>0 and i<2*n:
                    endpoints.append((xi,1,xj))
                    endpoints.append((xi,-1,xj))

    endpoints=[tuple(np.asarray(e)/np.sqrt(np.dot(np.asarray(e),np.asarray(e)))) for e in endpoints]

    return endpoints

def angle_projection(i,n):

  from numpy import tan, pi
  if i>=n:
    return tan((i-n)*pi/float(4*n))
  else:
    return -tan((n-i)*pi/float(4*n))

def compute_segment_length(img,vector,coords,limit=0.):
    """Calcul des deux longueurs incluses dans l'objet (pix de valeur >0) passant par point et de direction donnée par vector"""

    #Algo simple donnant les mêmes résultats que Bressenham
    #On choisit un point très très lointain si limit n'est pas fixé

    code="""
      int counter,nstep,i,j,k,l,end,s;
      float l1,l2;
      std::valarray<float> d(3),stepsize(3),p(3),temp(3),origin(3);
      std::valarray<int> sign(2),bc(2);
      counter=-1;
      sign[0]=1;sign[1]=-1;


      //Initialisation

      if (limit==0.) {
        for (j=0;j<3;j++){
        if (Nimg[j]>limit){
          limit=Nimg[j];
          }
        }
      }

      for (j=0;j<Ncoords[0];j++){
        origin[j]=(float)coords(j);
      }

      for (j=0;j<3;j++){
        d[j]=vector(j)*float(limit);
      }

      nstep=round(std::abs(d).max());

      //PArcours des deux directiosn opposées d et -d
      bc = 0;

      for (l=0;l<2;l++){
        d*=sign[l];
        stepsize=d/((float) nstep);
        p=origin;
        temp=origin;
        end=0;
        for (s = 0 ; s < nstep ; s++){
          for (i=0;i<3;i++){
            p[i]+=stepsize[i];
          }
          if (img(int(p[0]),int(p[1]),int(p[2]))<1){
            end=1;
            l1=0;
            l2=0;
            for (i=0;i<3;i++){
                l1 += (temp[i]-origin[i])*(temp[i]-origin[i]);
                l2 += (p[i]-temp[i])*(p[i]-temp[i]);
              }
            dist(l)=sqrt(l1)+sqrt(l2)/2;
            if (int(p[0]) == 0 || int(p[0]) == Nimg[0]-1 || int(p[0]) == 0 || int(p[1]) == Nimg[1]-1 || int(p[2]) == 0 || int(p[2]) == Nimg[2]-1) {
                bc[l] = 1;
            }
            //std::cout << "dist "<< l <<"="<<dist(l)<< std::endl;
            break;
          }
          for (i=0;i<3;i++){
          temp[i]=p[i];
          }
        }
        //Si on atteint la limite avant de sortir de l'objet
        if (end==0){
          //std::cout << "Limite "<< nstep <<" atteinte "<< origin[0] <<","<< origin[1] <<","<< origin[2] << std::endl;
          l1=0;
          for (i=0;i<3;i++){
                l1 += (temp[i]-origin[i])*(temp[i]-origin[i]);
          }
          dist(l)=sqrt(l1);
        }
      }
      //if (bc[0] == 1 && bc[1] == 0 ){
      //    dist(0) = std::max(dist(0),dist(1));
      //}else if (bc[0] == 0 && bc[1] == 1 ){
      //    dist(1) = std::max(dist(0),dist(1));
      //}else if (bc[0] == 1 && bc[1] == 1 ){
      //    dist(0) = std::max(dist(0),dist(1));
      //    dist(1) = dist(0);
      //}
      //Boucle sur les deux directions opposées

    """
    dist=np.zeros((2),dtype=np.float32)
    coords=np.asarray(coords)
    inline(code,['vector','coords','img','limit','dist'],
          headers=["<cmath>","<valarray>"],type_converters=converters.blitz,extra_compile_args =['-O3 -w'])

    return dist[0],dist[1]

def local_orientation_field(img,list_of_coords=None, rank=2, radius='average', n_dir=2,smooth=True, smoothsize=1,smooth_radius_mode='no',add_borders=True):

    """Computes the orientation tensor at each voxel and returns the chosen eigenvector/eigenrank
    INPUT
    \n-img: numpy array
    \n-list_of_coords: list of tuples representing the (x,y,z) coordinates of the voxel thtat must be treated. If None, all voxel with value >0 are treated.
    \n-rank: rank of returned eigenvector: \n
        - 0: minor axis\n
        - 1: major axis\n
        - 2: local direction\n
    \n- radius :
        \n-"average": average radius as defined in altendorf et al. 2009 - more stable than 'min' radius
        \n- "min": directed distance along the smallest eigenvector
        \n-"max": directed distance along the intermediate eigenvector
        \n-"eigenvalue": eigenvalue of order "rank"
        \n-"length": length i.e. directed distance along the highest eigenvector
        \n-"anisotropy": ratio (eigenval[2]-eigenval[1])/(eigenval[2]+eigenval[1]) -- only for 3D
    \n- n_dir : discretization of each space dimension into 2n+1 points. Gives a total of [(2*n+1)^3-(2*n-1)^3]/2 directions. n=1: 13 directions, n=2: 49 directions (default)
    \n- smooth: if True, the vector field is smoothed.
        \n The smoothed value is the largest eigenvector of the local orientation tensor computed from all neighbors directions, weighted by their computed radius
        \n When the field is smoothed, the scalar value computed in the previous step (length, major or minor axis, eigenvalue) is replaced by the eigenvalue
    \n- smoothsize: radius of the smoothing filter default: 1 (ie 26-cube)

    """
    global x
    global y
    global z
    global scalars
    global shared_img

    t0=time.time()
    if n_dir>2:
        print  "High number of tested directions to compute the directed distance transform. It may take a long time to run!!"

    if add_borders:
        if img.ndim == 2:
            temp = np.zeros((img.shape[0]+2,img.shape[1]+2,3))
        elif img.ndim == 3:
            temp = np.zeros(tuple([i+2 for i in img.shape]))
        else:
            print "Error ! Image must be 2 or 3 D !"
            import sys
            sys.exit(0)

        temp[1:-1,1:-1,1:-1] = img
        img = temp
        temp = None

    vectors = directions_endpoints(n_dir)
    half_chords = np.zeros((2*len(vectors),3))
    vectors = np.asarray(vectors)

    if list_of_coords is None:
        list_of_coords = zip(*np.where(img>0))

    print "{0} pixels à traiter".format(len(list_of_coords))

    dmax=float(2*max(img.shape))
    shape = img.shape
    x = shared_array(shape)
    y = shared_array(shape)
    z = shared_array(shape)
    scalars = shared_array(shape)
    shared_img = shared_array(shape,ctype=ctypes.c_uint8)
    shared_img = img
    img=None

    if smooth and smooth_radius_mode == 'radius' and radius != 'length':
        radius = 'length'
        print "When smooth mode is set to 'radius' mode must be 'length' -> changed !"

    partial_compute_local_dir = partial(compute_local_dir,vectors=vectors,half_chords=half_chords,radius=radius,rank=rank,limit=dmax)
    #pool = multiprocessing.Pool(NCPU)
    #pool.map(partial_compute_local_dir, list_of_coords)
    #pool.close()
    #pool.join()
    #pool.terminate()
    map(partial_compute_local_dir, list_of_coords)
    name = {0:"minor axis",1:"major axis",2:"local orientation"}
    print radius, " and ", name[rank],"field computed in ", time.time()-t0, "s"

    if smooth:
        t1 = time.time()
        print "Smoothing",
        partial_smooth = partial(local_smooth,vectors=vectors,half_chords=half_chords,smoothsize=smoothsize,radius_mode=smooth_radius_mode)
        pool = multiprocessing.Pool(processes=(NCPU))
        pool.map(partial_smooth, list_of_coords)
        pool.close()
        pool.join()
        print " finished in ", time.time()-t1, "s"

    print "Total computation time :", time.time()-t0

    if add_borders:
        return x[1:-1,1:-1,1:-1],y[1:-1,1:-1,1:-1],z[1:-1,1:-1,1:-1],scalars[1:-1,1:-1,1:-1]
    else:
        return x,y,z,scalars
