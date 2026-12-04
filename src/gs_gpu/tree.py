"""Compile/load the small C++ geometry builder, without a Torch ABI dependency."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import numpy as np
from scipy.sparse import coo_matrix
from .cache import cache_directory


def csr_pairs(a,b,count,diagonal=False):
    off=a!=b
    row=np.concatenate([a,b[off]]);col=np.concatenate([b,a[off]])
    matrix=coo_matrix((np.ones(len(row),np.int8),(row,col)),shape=(count,count)).tocsr()
    assert matrix.nnz==len(row),'Duplicate interaction block'
    return matrix.indptr.astype(np.int32),matrix.indices.astype(np.int32)


def build_tree(x,leaf_size=32,max_depth=16,theta=.4,max_pairs=10_000_000):
    source=Path(__file__).with_name('tree.cpp')
    tag=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    build=cache_directory()/'tree';build.mkdir(parents=True,exist_ok=True)
    so=build/('tree_'+tag+'.so')
    if not so.exists():
        temporary=build/('tree_'+tag+'_'+str(os.getpid())+'.so')
        subprocess.run(['g++','-O3','-std=c++14','-shared','-fPIC',str(source),'-o',str(temporary)],check=True)
        temporary.replace(so)
    lib=ct.CDLL(str(so));ip=ct.POINTER(ct.c_int);dp=ct.POINTER(ct.c_double)
    lib.gs_tree_build.argtypes=[dp,ct.c_int,ct.c_int,ct.c_int,ct.c_double,ct.c_int,ct.c_char_p,ct.c_int]
    lib.gs_tree_build.restype=ct.c_void_p
    lib.gs_tree_size.argtypes=[ct.c_void_p,ct.c_int];lib.gs_tree_size.restype=ct.c_int64
    lib.gs_tree_int.argtypes=[ct.c_void_p,ct.c_int];lib.gs_tree_int.restype=ip
    lib.gs_tree_double.argtypes=[ct.c_void_p,ct.c_int];lib.gs_tree_double.restype=dp
    lib.gs_tree_free.argtypes=[ct.c_void_p]
    x=np.ascontiguousarray(x,dtype=np.float64);error=ct.create_string_buffer(1024)
    ptr=lib.gs_tree_build(x.ctypes.data_as(dp),len(x),leaf_size,max_depth,theta,max_pairs,error,1024)
    if not ptr:raise RuntimeError(error.value.decode())
    try:
        integers=[np.ctypeslib.as_array(lib.gs_tree_int(ptr,i),shape=(lib.gs_tree_size(ptr,i),)).copy()
                  if lib.gs_tree_size(ptr,i) else np.empty(0,np.int32) for i in range(11)]
        doubles=[np.ctypeslib.as_array(lib.gs_tree_double(ptr,i),shape=(lib.gs_tree_size(ptr,i+11),)).copy() for i in range(3)]
        work=int(lib.gs_tree_size(ptr,14))
    finally:lib.gs_tree_free(ptr)
    names=['order','parent','children','start','end','depth','point_leaf','far_a','far_b','near_a','near_b']
    result=dict(zip(names,integers));result.update(center=doubles[0].reshape(-1,3),radius=doubles[1],cov=doubles[2].reshape(-1,3,3))
    result['children']=result['children'].reshape(-1,8)
    m=len(result['parent']);result['nodes']=m
    result['far_ptr'],result['far_col']=csr_pairs(result['far_a'],result['far_b'],m)
    result['near_ptr'],result['near_col']=csr_pairs(result['near_a'],result['near_b'],m)
    result['leaves']=np.flatnonzero(result['children'][:,0:8].max(axis=1)<0).astype(np.int32)
    result['levels']=[np.flatnonzero(result['depth']==d).astype(np.int32) for d in range(result['depth'].max()+1)]
    result['near_point_pairs']=work
    return result
