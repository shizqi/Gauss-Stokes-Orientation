"""Device-vector LSQR (undamped); scalar recurrences stay in host float64.

Adapted from SciPy's Paige--Saunders LSQR implementation and stopping rules.
Copyright (c) 2006, Systems Optimization Laboratory. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
* Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
* Neither the name of Stanford University nor the names of its contributors
  may be used to endorse or promote products derived from this software
  without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
"""
import math
import time
import cupy as cp


def norm(x):
    return math.sqrt(float(cp.sum(x*x,dtype=cp.float64).get()))


def lsqr(matvec,rmatvec,b,n,atol=2e-6,btol=2e-6,iter_lim=320,conlim=1e8,progress=0):
    if iter_lim<1 or atol<0 or btol<0:raise ValueError('Invalid LSQR parameters')
    # Long float32 solves lose accuracy if thousands of small updates are
    # accumulated into a float32 solution. Keep only this accumulator in double;
    # Krylov vectors and expensive kernel applications retain the input dtype.
    x=cp.zeros(n,dtype=cp.float64);u=b.copy();bnorm=norm(u);beta=bnorm
    if beta:u/=beta
    v=rmatvec(u);alpha=norm(v)
    if alpha:v/=alpha
    w=v.copy();rhobar=alpha;phibar=beta
    anorm=acond=ddnorm=xnorm=xxnorm=z=sn2=0.;cs2=-1.;stop=0
    rnorm=beta;arnorm=alpha*beta;history=[];start=time.perf_counter();itn=0
    if arnorm==0:return x,dict(istop=0,iterations=0,history=[],rnorm=beta,arnorm=0.,anorm=0.,acond=0.)
    for itn in range(1,iter_lim+1):
        u=matvec(v)-alpha*u;beta=norm(u)
        if beta>0:
            u/=beta;anorm=math.sqrt(anorm*anorm+alpha*alpha+beta*beta)
            v=rmatvec(u)-beta*v;alpha=norm(v)
            if alpha>0:v/=alpha
        rho=math.hypot(rhobar,beta)
        if rho==0:stop=0;break
        cs=rhobar/rho;sn=beta/rho;theta=sn*alpha;rhobar=-cs*alpha
        phi=cs*phibar;phibar=sn*phibar;tau=sn*phi
        ddnorm+=(norm(w)/rho)**2
        x+=(phi/rho)*w;w=v-(theta/rho)*w
        delta=sn2*rho;gambar=-cs2*rho;rhs=phi-delta*z
        zbar=rhs/gambar if gambar else 0.;xnorm=math.sqrt(xxnorm+zbar*zbar)
        gamma=math.hypot(gambar,theta)
        if gamma:cs2=gambar/gamma;sn2=theta/gamma;z=rhs/gamma
        xxnorm+=z*z;acond=anorm*math.sqrt(ddnorm);rnorm=abs(phibar);arnorm=alpha*abs(tau)
        test1=rnorm/bnorm;test2=arnorm/(anorm*rnorm+1e-300);test3=1/(acond+1e-300)
        scaled=test1/(1+anorm*xnorm/bnorm);rtol=btol+atol*anorm*xnorm/bnorm
        if itn>=iter_lim:stop=7
        if 1+test3<=1:stop=6
        if 1+test2<=1:stop=5
        if 1+scaled<=1:stop=4
        if conlim>0 and test3<=1/conlim:stop=3
        if test2<=atol:stop=2
        if test1<=rtol:stop=1
        if not all(math.isfinite(t) for t in [rnorm,arnorm,anorm,acond]):raise FloatingPointError('LSQR numerical breakdown')
        if itn==1 or itn%10==0 or stop:
            history.append(dict(iteration=itn,relative_residual=test1,normal_residual_test=test2,seconds=time.perf_counter()-start))
        if progress and (itn==1 or itn%progress==0 or stop):
            print('LSQR %d: residual %.3e, normal test %.3e, %.1fs, stop %d'%(itn,test1,test2,time.perf_counter()-start,stop),flush=True)
        if stop:break
    return x,dict(istop=stop,iterations=itn,history=history,rnorm=rnorm,arnorm=arnorm,anorm=anorm,acond=acond)
