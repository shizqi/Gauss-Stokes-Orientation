"""Experimental right preconditioners; original equations and GS source preserved."""
from pathlib import Path
import time
import numpy as np
import cupy as cp
from gs_gpu.operator import GaussStokesGPU
from gs_gpu.lsqr import lsqr,norm

class ExperimentalGS(GaussStokesGPU):
    def __init__(self,*args,preconditioner='jacobi',**kwargs):
        if preconditioner not in ['none','jacobi','block-jacobi']:raise ValueError(preconditioner)
        super().__init__(*args,preconditioner='jacobi' if preconditioner=='block-jacobi' else preconditioner,**kwargs)
        self.preconditioner=preconditioner;self.info['preconditioner']=preconditioner
        self.info['additional_preconditioner_setup_seconds']=0.
        if preconditioner=='block-jacobi':
            start=time.perf_counter()
            code='typedef '+('float' if self.dtype==np.float32 else 'double')+' real;\n'
            code+=Path(__file__).with_name('kernels.cu').read_text()
            code+=Path(__file__).with_name('block_kernels.cu').read_text()
            self.block_module=cp.RawModule(code=code,options=('--std=c++11',))
            self.block_kernels={n:self.block_module.get_function(n) for n in ['block_cross_near','block_cross_far','block_factor','block_apply','block_apply64']}
            t=self.tree;dummy=cp.zeros(1,dtype=cp.int32);cross=cp.empty((self.N,3),dtype=cp.float64)
            arg=[t.get(k,dummy) for k in ['point_leaf','near_ptr','near_col','start','end']]
            self.block_launch('block_cross_near',self.N,(self.N,self.x,*arg,self.eps2,self.sk,self.se,int(self.backend=='direct'),cross))
            if self.backend=='tree':
                poly=cp.empty((self.nodes,3,13),dtype=cp.float64)
                self.block_launch('block_cross_far',self.nodes,(self.nodes,t['far_ptr'],t['far_col'],t['start'],t['end'],t['center'],t['stats'],self.eps2,self.sk,self.se,poly))
                for level in self.levels[1:]:self.launch('diagonal_down',len(level),(len(level),level,t['parent'],t['center'],poly))
                self.launch('diagonal_evaluate',self.N,(self.N,self.x,t['point_leaf'],t['center'],poly,cross))
                cross=cp.ascontiguousarray(cross[self.inverse]);del poly
            degree=np.bincount(self.edges_host[:,0],weights=self.weights_host,minlength=self.N)+np.bincount(self.edges_host[:,1],weights=self.weights_host,minlength=self.N)
            diag=cp.ascontiguousarray(self.diagonalP+self.lam*cp.asarray(degree[:,None]))
            self.block_inverse_lower=cp.empty((self.N,6),dtype=self.dtype);failures=cp.zeros(1,dtype=cp.int32)
            self.block_launch('block_factor',self.N,(self.N,diag,cross,self.block_inverse_lower,failures))
            if int(failures.get()[0]) or not bool(cp.isfinite(self.block_inverse_lower).all().get()):raise FloatingPointError('Non-SPD or nonfinite block preconditioner')
            cp.cuda.Stream.null.synchronize();elapsed=time.perf_counter()-start
            self.info['additional_preconditioner_setup_seconds']=elapsed
            self.info['setup_seconds']+=elapsed
            self.info['block_preconditioner']='R=L^{-T}, where L L^T equals each 3x3 diagonal block of A^T A; adjoint uses R^T=L^{-1}'

    def block_launch(self,name,count,args):
        if count:self.block_kernels[name](((int(count)+127)//128,),(128,),args)

    def apply_right(self,v,adjoint=False):
        if self.preconditioner=='none':return v
        if self.preconditioner=='jacobi':return v*self.right_scale
        v=cp.ascontiguousarray(v);out=cp.empty_like(v)
        name='block_apply64' if v.dtype==cp.float64 else 'block_apply'
        self.block_launch(name,self.N,(self.N,self.block_inverse_lower,v,int(adjoint),out))
        return out

    def solve(self,atol=1e-4,btol=1e-4,iter_lim=100,progress=10,residual_corrections=5):
        if residual_corrections<0:raise ValueError('residual_corrections must be nonnegative')
        rhs=cp.zeros(self.shape[0],dtype=self.dtype);rhs[:4*self.N].reshape(self.N,4)[:,0]=.5
        cp.cuda.Stream.null.synchronize();start=time.perf_counter()
        mv=lambda v:self.matvec(self.apply_right(v))
        rmv=lambda v:self.apply_right(self.rmatvec(v),adjoint=True)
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
            q=self.apply_right(z)
            residual=self.matvec(q)-rhs;gradient=self.rmatvec(residual)
            rn=norm(residual);gn=norm(gradient)
            scaled_gradient=self.apply_right(gradient,adjoint=True)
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
