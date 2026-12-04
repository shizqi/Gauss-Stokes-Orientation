"""Regularized Gauss--Stokes with exact GPU or fixed dual-tree expansion.

Far blocks use F(ca-cb)+DF(ca-cb)(delta_a-delta_b), a first-order
Taylor multipole/local expansion. The same symmetric geometry partition
defines the exact algebraic transpose. This is a low-order FMM-style
implementation, not a high-order Laplace/Stokes FMM library.
"""
import os
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree

from .cache import cache_directory
os.environ.setdefault('CUPY_CACHE_DIR',str(cache_directory()/'cupy'))
import cupy as cp
from .tree import build_tree
from .lsqr import lsqr,norm


class GaussStokesGPU:
    def __init__(self,x,k=2,c=.35,beta=1.,backend='tree',theta=.25,leaf_size=32,
                 max_depth=16,max_pairs=20_000_000,dtype='float32',preconditioner='jacobi'):
        begin=time.perf_counter()
        if dtype not in ['float32','float64'] or backend not in ['tree','direct']:
            raise ValueError('dtype must be float32/float64; backend must be tree/direct')
        self.dtype=np.dtype(dtype);self.real=self.dtype.type;self.backend=backend
        if preconditioner not in ['none','jacobi']:raise ValueError('Unknown preconditioner')
        self.preconditioner=preconditioner
        original=np.asarray(x,dtype=float)
        if original.ndim!=2 or original.shape[1]!=3 or len(original)<2 or not np.isfinite(original).all():
            raise ValueError('Expected at least two finite XYZ points')
        if k<1 or c<=0 or beta<0:raise ValueError('Invalid GS parameters')
        self.N=n=len(original)
        if n>=np.iinfo(np.int32).max//4:raise ValueError('Point count exceeds 32-bit kernel indexing')
        self.L=float(np.sqrt(np.mean(np.sum((original-original.mean(0))**2,axis=1))))
        if self.L<=0:raise ValueError('Zero extent cloud')
        self.eps=c*self.L*n**(-.25);self.eps2=self.real(self.eps**2)
        self.sk=self.real(1/(4*np.pi*n));self.se=self.real(1/(8*np.pi*n*self.L))
        code='typedef '+('float' if dtype=='float32' else 'double')+' real;\n'+Path(__file__).with_name('kernels.cu').read_text()
        names=['direct_apply','sampled_direct','near_apply','leaf_moments','upward','m2l','downward','evaluate_local',
               'graph_forward','graph_adjoint','trace_near','trace_far',
               'diagonal_far','diagonal_down','diagonal_near','diagonal_evaluate']
        self.module=cp.RawModule(code=code,options=('--std=c++11',))
        self.kernels={s:self.module.get_function(s) for s in names}
        self.host_tree=None;self.tree={};self.levels=[]
        working=original.astype(self.dtype)
        if backend=='tree':
            t=build_tree(working,leaf_size,max_depth,theta,max_pairs);self.host_tree=t
            centers=t['center'].astype(self.dtype);delta=t['center']-centers.astype(float)
            counts=t['end']-t['start']
            stats=np.column_stack([counts[:,None]*delta,(t['cov']+counts[:,None,None]*delta[:,:,None]*delta[:,None,:]).reshape(-1,9)])
            for key in ['parent','children','start','end','point_leaf','far_a','far_b','far_ptr','far_col','near_ptr','near_col','leaves']:
                self.tree[key]=cp.asarray(t[key])
            self.tree['center']=cp.asarray(centers);self.tree['stats']=cp.asarray(stats)
            self.levels=[cp.asarray(level) for level in t['levels']]
            order=t['order'];self.order=cp.asarray(order);self.inverse=cp.asarray(np.argsort(order).astype(np.int32))
            self.x=cp.asarray(working[order]);self.nodes=t['nodes']
            self.info=dict(backend='tree',order=1,theta=theta,leaf_size=leaf_size,nodes=self.nodes,
                           leaves=len(t['leaves']),depth=len(self.levels)-1,
                           far_blocks=len(t['far_a']),near_blocks=len(t['near_a']),
                           near_ordered_point_pairs=t['near_point_pairs'],
                           dense_ordered_point_pairs=n*n)
        else:
            self.x=cp.asarray(working);self.nodes=0;self.order=self.inverse=None
            self.info=dict(backend='direct',dense_ordered_point_pairs=n*n)
        # Graph construction on original coordinates retains the original GS
        # neighbor, edge-ordering and weight rules. Only kernel arithmetic is cast.
        _,nn=cKDTree(original).query(original,k=min(n,k+1))
        src=np.repeat(np.arange(n,dtype=np.int64),nn.shape[1]-1);dst=nn[:,1:].ravel().astype(np.int64)
        keep=src!=dst;lo=np.minimum(src[keep],dst[keep]);hi=np.maximum(src[keep],dst[keep])
        keys=np.unique(lo*n+hi)
        edges=np.column_stack([keys//n,keys%n]).astype(np.int32)
        lens=np.linalg.norm(original[edges[:,0]]-original[edges[:,1]],axis=1);scale=float(np.median(lens))
        if scale<=0:raise ValueError('Zero median graph distance; deduplicate the input points')
        weights=np.exp(-(lens/scale)**2);self.edges_host=edges;self.weights_host=weights
        self.edges=cp.asarray(edges);self.edge_count=len(edges);self.traceG=float(6*weights.sum())
        self.diagonalP=self._diagonal();self.traceP=float(cp.sum(self.diagonalP).get())
        self.lam=float(beta*self.traceP/self.traceG)
        self.graph_weights=cp.asarray(np.sqrt(self.lam*weights),dtype=self.dtype)
        degree=np.bincount(edges[:,0],weights=weights,minlength=n)+np.bincount(edges[:,1],weights=weights,minlength=n)
        diag=self.diagonalP+self.lam*cp.asarray(degree[:,None])
        if not bool(cp.all(cp.isfinite(diag)&(diag>0)).get()):raise FloatingPointError('Invalid operator column norms')
        self.right_scale=cp.asarray(1/cp.sqrt(diag),dtype=self.dtype).ravel() if preconditioner=='jacobi' else None
        self.shape=(4*n+3*len(edges),3*n);self.matvec_calls=self.rmatvec_calls=0
        cp.cuda.Stream.null.synchronize()
        self.info.update(N=n,dtype=dtype,L=self.L,epsilon=self.eps,k=k,c=c,beta=beta,
                         graph_edges=self.edge_count,traceP=self.traceP,lambda_graph=self.lam,
                         setup_seconds=time.perf_counter()-begin,preconditioner=preconditioner)

    def _diagonal(self):
        t=self.tree;dummy=cp.zeros(1,dtype=cp.int32);result=cp.empty((self.N,3),dtype=cp.float64)
        arg=[t.get(k,dummy) for k in ['point_leaf','near_ptr','near_col','start','end']]
        self.launch('diagonal_near',self.N,(self.N,self.x,*arg,self.eps2,self.sk,self.se,int(self.backend=='direct'),result))
        if self.backend=='tree':
            poly=cp.empty((self.nodes,3,13),dtype=cp.float64)
            self.launch('diagonal_far',self.nodes,(self.nodes,t['far_ptr'],t['far_col'],t['start'],t['end'],t['center'],t['stats'],self.eps2,self.sk,self.se,poly))
            for level in self.levels[1:]:
                self.launch('diagonal_down',len(level),(len(level),level,t['parent'],t['center'],poly))
            self.launch('diagonal_evaluate',self.N,(self.N,self.x,t['point_leaf'],t['center'],poly,result))
            result=cp.ascontiguousarray(result[self.inverse])
        return result

    def launch(self,name,count,args):
        if count:self.kernels[name](((int(count)+127)//128,),(128,),args)

    def _trace(self):
        partial=cp.empty(self.N,dtype=cp.float64);t=self.tree
        dummy=cp.zeros(1,dtype=cp.int32)
        arg=[t.get(k,dummy) for k in ['point_leaf','near_ptr','near_col','start','end']]
        self.launch('trace_near',self.N,(self.N,self.x,*arg,self.eps2,self.sk,self.se,int(self.backend=='direct'),partial))
        result=float(cp.sum(partial).get())
        if self.backend=='tree' and len(t['far_a']):
            partial=cp.empty(len(t['far_a']),dtype=cp.float64)
            self.launch('trace_far',len(partial),(len(partial),t['far_a'],t['far_b'],t['start'],t['end'],t['center'],t['stats'],self.eps2,self.sk,self.se,partial))
            result+=float(cp.sum(partial).get())
        if not np.isfinite(result) or result<=0:raise FloatingPointError('Invalid operator Frobenius norm')
        return result

    def _apply(self,values,adj):
        indim,outdim=(4,3) if adj else (3,4)
        q=cp.ascontiguousarray(cp.asarray(values,dtype=self.dtype).reshape(self.N,indim))
        if self.backend=='direct':
            out=cp.empty((self.N,outdim),dtype=self.dtype)
            self.launch('direct_apply',self.N,(self.N,self.x,q,self.eps2,self.sk,self.se,adj,out))
            return out
        q=cp.ascontiguousarray(q[self.order]);t=self.tree
        mom=cp.empty((self.nodes,indim,4),dtype=self.dtype)
        local=cp.empty((self.nodes,outdim,4),dtype=self.dtype)
        self.launch('leaf_moments',len(t['leaves']),(len(t['leaves']),t['leaves'],t['start'],t['end'],self.x,t['center'],q,indim,mom))
        for level in self.levels[::-1]:
            self.launch('upward',len(level),(len(level),level,t['children'],t['center'],indim,mom))
        self.launch('m2l',self.nodes,(self.nodes,t['far_ptr'],t['far_col'],t['center'],mom,self.eps2,self.sk,self.se,adj,local))
        for level in self.levels[1:]:
            self.launch('downward',len(level),(len(level),level,t['parent'],t['center'],outdim,local))
        out=cp.empty((self.N,outdim),dtype=self.dtype)
        self.launch('near_apply',self.N,(self.N,self.x,q,t['point_leaf'],t['near_ptr'],t['near_col'],t['start'],t['end'],self.eps2,self.sk,self.se,adj,out))
        self.launch('evaluate_local',self.N,(self.N,self.x,t['point_leaf'],t['center'],local,outdim,out))
        return cp.ascontiguousarray(out[self.inverse])

    def forward(self,q):
        """Return N x 4 interleaved [Gauss, Stokes/L] rows, original point order."""
        return self._apply(q,0)

    def adjoint(self,w):
        return self._apply(w,1)

    def exact_queries(self,queries,q):
        """Exact GPU evaluation at selected positions, with all N sources."""
        queries=cp.ascontiguousarray(cp.asarray(queries,dtype=self.dtype))
        q=cp.ascontiguousarray(cp.asarray(q,dtype=self.dtype).reshape(self.N,3))
        if self.backend=='tree':q=cp.ascontiguousarray(q[self.order])
        result=cp.empty((len(queries),4),dtype=self.dtype)
        self.launch('sampled_direct',len(queries),(len(queries),self.N,queries,self.x,q,self.eps2,self.sk,self.se,result))
        return result

    def matvec(self,q):
        self.matvec_calls+=1;q=cp.ascontiguousarray(cp.asarray(q,dtype=self.dtype).reshape(self.N,3))
        result=cp.empty(self.shape[0],dtype=self.dtype);result[:4*self.N]=self.forward(q).ravel()
        self.launch('graph_forward',3*self.edge_count,(self.edge_count,self.edges,self.graph_weights,q,result[4*self.N:]))
        return result

    def rmatvec(self,y):
        self.rmatvec_calls+=1;y=cp.ascontiguousarray(cp.asarray(y,dtype=self.dtype))
        result=self.adjoint(y[:4*self.N].reshape(self.N,4))
        self.launch('graph_adjoint',3*self.edge_count,(self.edge_count,self.edges,self.graph_weights,y[4*self.N:],result))
        return result.ravel()

    def solve(self,atol=2e-6,btol=2e-6,iter_lim=2000,progress=10,residual_corrections=5):
        if residual_corrections<0:raise ValueError('residual_corrections must be nonnegative')
        rhs=cp.zeros(self.shape[0],dtype=self.dtype);rhs[:4*self.N].reshape(self.N,4)[:,0]=.5
        cp.cuda.Stream.null.synchronize();start=time.perf_counter()
        mv=self.matvec if self.right_scale is None else lambda v:self.matvec(v*self.right_scale)
        rmv=self.rmatvec if self.right_scale is None else lambda v:self.rmatvec(v)*self.right_scale
        total_iterations=0;phases=[];history=[];operator_scale=0.;correction_rhs=rhs
        z=cp.zeros(self.shape[1],dtype=cp.float64);bnorm=.5*np.sqrt(self.N)
        for phase in range(residual_corrections+1):
            dz,info=lsqr(mv,rmv,correction_rhs,self.shape[1],atol,btol,iter_lim-total_iterations,progress=progress)
            z+=dz;operator_scale=max(operator_scale,info['anorm'])
            phase_rhs_norm=norm(correction_rhs)
            for row in info['history']:
                row=dict(row,phase=phase,iteration=row['iteration']+total_iterations,
                         phase_rhs_norm=phase_rhs_norm)
                history.append(row)
            total_iterations+=info['iterations']
            q=z if self.right_scale is None else z*self.right_scale
            residual=self.matvec(q)-rhs;gradient=self.rmatvec(residual)
            rn=norm(residual);gn=norm(gradient)
            scaled_gradient=gradient if self.right_scale is None else gradient*self.right_scale
            normal_test=norm(scaled_gradient)/(operator_scale*rn+1e-300)
            residual_tolerance=btol+atol*operator_scale*norm(z)/bnorm
            certified=normal_test<=atol or rn/bnorm<=residual_tolerance
            phases.append(dict(phase=phase,iterations=info['iterations'],istop=info['istop'],
                               true_normal_test=normal_test,true_relative_residual=rn/bnorm))
            if certified or total_iterations>=iter_lim or info['istop'] not in [0,1,2,4,5]:break
            if phase<residual_corrections:
                if progress:print('Recomputing residual; correction phase %d (true normal test %.3e)'%(phase+1,normal_test),flush=True)
                correction_rhs=-residual
        info.update(iterations=total_iterations,history=history,phases=phases,
                    residual_correction_phases=len(phases)-1,normal_test_operator_scale=operator_scale,
                    residual_correction_limit=residual_corrections,
                    solution_accumulation_dtype='float64')
        frobenius=(self.traceP+self.lam*self.traceG)**.5
        cp.cuda.Stream.null.synchronize()
        info.update(solve_seconds=time.perf_counter()-start,true_residual_norm=rn,
                    true_relative_residual=rn/(.5*np.sqrt(self.N)),true_normal_residual_norm=gn,
                    true_relative_stationarity=gn/(frobenius*rn+1e-300),
                    true_preconditioned_normal_test=normal_test,
                    compatible_residual_tolerance=residual_tolerance,
                    lsqr_reported_converged=info['istop'] in [0,1,2,4,5],
                    converged=bool(info['istop'] in [0,1,2,4,5] and certified),
                    atol=atol,btol=btol,iteration_limit=iter_lim,
                    gauss_residual_rms=norm(residual[:4*self.N].reshape(self.N,4)[:,0])/np.sqrt(self.N),
                    stokes_residual_rms=norm(residual[:4*self.N].reshape(self.N,4)[:,1:])/np.sqrt(self.N),
                    weighted_graph_residual_norm=norm(residual[4*self.N:]),
                    matvec_calls=self.matvec_calls,rmatvec_calls=self.rmatvec_calls,
                    gpu_pool_reserved_bytes=cp.get_default_memory_pool().total_bytes(),
                    gpu_pool_live_bytes=cp.get_default_memory_pool().used_bytes())
        return cp.asnumpy(q.reshape(self.N,3)),dict(self.info,**info)
