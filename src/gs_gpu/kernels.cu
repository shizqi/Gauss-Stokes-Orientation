// Smooth Gauss + divergence-preserving regularized Stokes kernels.
// `real` is supplied as float or double by the Python RawModule loader.
// F has shape (4,3); D[l] = dF/dd_l. All 1/N and 1/L factors are included.
__device__ __forceinline__ void eval_f(real x,real y,real z,real eps2,real sk,real se,real* F) {
    real d[3]={x,y,z},r2=x*x+y*y+z*z,t=r2+eps2,u=rsqrt(t);u=u*u*u;
    #pragma unroll
    for(int a=0;a<3;a++) {
        F[a]=-sk*d[a]*u;
        #pragma unroll
        for(int b=0;b<3;b++) F[(a+1)*3+b]=se*((a==b?r2+2*eps2:0)+d[a]*d[b])*u;
    }
}
__device__ __forceinline__ void eval_fd(real x,real y,real z,real eps2,real sk,real se,real* F,real* D) {
    real d[3]={x,y,z},r2=x*x+y*y+z*z,t=r2+eps2,u=rsqrt(t);u=u*u*u;
    #pragma unroll
    for(int a=0;a<3;a++) {
        F[a]=-sk*d[a]*u;
        #pragma unroll
        for(int l=0;l<3;l++) D[l*12+a]=-sk*u*((a==l?1:0)-3*d[a]*d[l]/t);
        #pragma unroll
        for(int b=0;b<3;b++) {
            real h=(a==b?r2+2*eps2:0)+d[a]*d[b];
            F[(a+1)*3+b]=se*h*u;
            #pragma unroll
            for(int l=0;l<3;l++) D[l*12+(a+1)*3+b]=se*u*((a==b?2*d[l]:0)+(a==l?d[b]:0)+(b==l?d[a]:0)-3*h*d[l]/t);
        }
    }
}
extern "C" __global__ void direct_apply(int n,const real* x,const real* q,real eps2,real sk,real se,int adj,real* out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
    real s[4]={0,0,0,0};
    for(int j=0;j<n;j++) {
        real sign=adj?-1:1,F[12];
        eval_f(sign*(x[3*i]-x[3*j]),sign*(x[3*i+1]-x[3*j+1]),sign*(x[3*i+2]-x[3*j+2]),eps2,sk,se,F);
        if(!adj) {
            #pragma unroll
            for(int r=0;r<4;r++) {
                #pragma unroll
                for(int c=0;c<3;c++) s[r]+=F[r*3+c]*q[j*3+c];
            }
        } else {
            #pragma unroll
            for(int c=0;c<3;c++) {
                #pragma unroll
                for(int r=0;r<4;r++) s[c]+=F[r*3+c]*q[j*4+r];
            }
        }
    }
    int dim=adj?3:4;for(int r=0;r<dim;r++)out[i*dim+r]=s[r];
}
extern "C" __global__ void sampled_direct(int nq,int n,const real* queries,const real* x,const real* q,real eps2,real sk,real se,real* out) {
    // Audit sums use float64 accumulation, even for float32 kernel values.
    // This avoids mistaking a million-term summation drift for tree error.
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=nq)return;double s[4]={0,0,0,0};
    for(int j=0;j<n;j++) {
        real F[12];eval_f(queries[3*i]-x[3*j],queries[3*i+1]-x[3*j+1],queries[3*i+2]-x[3*j+2],eps2,sk,se,F);
        #pragma unroll
        for(int r=0;r<4;r++) {
            #pragma unroll
            for(int c=0;c<3;c++)s[r]+=double(F[r*3+c])*q[3*j+c];
        }
    }
    for(int r=0;r<4;r++)out[4*i+r]=s[r];
}
extern "C" __global__ void near_apply(int n,const real* x,const real* q,const int* leaf,const int* ptr,const int* col,const int* start,const int* end,real eps2,real sk,real se,int adj,real* out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
    real s[4]={0,0,0,0};int a=leaf[i];
    for(int p=ptr[a];p<ptr[a+1];p++) for(int j=start[col[p]];j<end[col[p]];j++) {
        real sign=adj?-1:1,F[12];
        eval_f(sign*(x[3*i]-x[3*j]),sign*(x[3*i+1]-x[3*j+1]),sign*(x[3*i+2]-x[3*j+2]),eps2,sk,se,F);
        if(!adj) {
            #pragma unroll
            for(int r=0;r<4;r++) {
                #pragma unroll
                for(int c=0;c<3;c++)s[r]+=F[r*3+c]*q[j*3+c];
            }
        } else {
            #pragma unroll
            for(int c=0;c<3;c++) {
                #pragma unroll
                for(int r=0;r<4;r++)s[c]+=F[r*3+c]*q[j*4+r];
            }
        }
    }
    int dim=adj?3:4;for(int r=0;r<dim;r++)out[i*dim+r]=s[r];
}
extern "C" __global__ void leaf_moments(int count,const int* ids,const int* start,const int* end,const real* x,const real* center,const real* q,int dim,real* mom) {
    int t=blockDim.x*blockIdx.x+threadIdx.x;if(t>=count)return;int a=ids[t];real s[16]={0};
    for(int j=start[a];j<end[a];j++) for(int r=0;r<dim;r++) {
        real v=q[j*dim+r];s[r*4]+=v;
        #pragma unroll
        for(int l=0;l<3;l++)s[r*4+l+1]+=v*(x[j*3+l]-center[a*3+l]);
    }
    for(int k=0;k<dim*4;k++)mom[a*dim*4+k]=s[k];
}
extern "C" __global__ void upward(int count,const int* ids,const int* children,const real* center,int dim,real* mom) {
    int t=blockDim.x*blockIdx.x+threadIdx.x;if(t>=count)return;int a=ids[t];real s[16]={0};bool found=false;
    for(int z=0;z<8;z++) {
        int b=children[a*8+z];if(b<0)continue;found=true;
        for(int r=0;r<dim;r++) {
            real v=mom[b*dim*4+r*4];s[r*4]+=v;
            #pragma unroll
            for(int l=0;l<3;l++)s[r*4+l+1]+=mom[b*dim*4+r*4+l+1]+(center[b*3+l]-center[a*3+l])*v;
        }
    }
    if(found)for(int k=0;k<dim*4;k++)mom[a*dim*4+k]=s[k];
}
extern "C" __global__ void m2l(int nn,const int* ptr,const int* col,const real* center,const real* mom,real eps2,real sk,real se,int adj,real* local) {
    int a=blockDim.x*blockIdx.x+threadIdx.x;if(a>=nn)return;real s[16]={0};
    for(int p=ptr[a];p<ptr[a+1];p++) {
        int b=col[p];real sign=adj?-1:1,F[12],D[36];
        eval_fd(sign*(center[a*3]-center[b*3]),sign*(center[a*3+1]-center[b*3+1]),sign*(center[a*3+2]-center[b*3+2]),eps2,sk,se,F,D);
        if(!adj) {
            #pragma unroll
            for(int r=0;r<4;r++) {
                #pragma unroll
                for(int c=0;c<3;c++) {
                    real v=mom[b*12+c*4];s[r*4]+=F[r*3+c]*v;
                    #pragma unroll
                    for(int l=0;l<3;l++) {
                        real d=D[l*12+r*3+c];
                        s[r*4]-=d*mom[b*12+c*4+l+1];s[r*4+l+1]+=d*v;
                    }
                }
            }
        } else {
            #pragma unroll
            for(int c=0;c<3;c++) {
                #pragma unroll
                for(int r=0;r<4;r++) {
                    real v=mom[b*16+r*4];s[c*4]+=F[r*3+c]*v;
                    #pragma unroll
                    for(int l=0;l<3;l++) {
                        real d=D[l*12+r*3+c];
                        s[c*4]+=d*mom[b*16+r*4+l+1];s[c*4+l+1]-=d*v;
                    }
                }
            }
        }
    }
    int dim=adj?3:4;for(int k=0;k<dim*4;k++)local[a*dim*4+k]=s[k];
}
extern "C" __global__ void downward(int count,const int* ids,const int* parent,const real* center,int dim,real* local) {
    int t=blockDim.x*blockIdx.x+threadIdx.x;if(t>=count)return;int a=ids[t],b=parent[a];if(b<0)return;
    for(int r=0;r<dim;r++) {
        real v=local[b*dim*4+r*4];
        #pragma unroll
        for(int l=0;l<3;l++) {
            real g=local[b*dim*4+r*4+l+1];v+=g*(center[a*3+l]-center[b*3+l]);
            local[a*dim*4+r*4+l+1]+=g;
        }
        local[a*dim*4+r*4]+=v;
    }
}
extern "C" __global__ void evaluate_local(int n,const real* x,const int* leaf,const real* center,const real* local,int dim,real* out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;int a=leaf[i];
    for(int r=0;r<dim;r++) {
        real s=local[a*dim*4+r*4];
        #pragma unroll
        for(int l=0;l<3;l++)s+=local[a*dim*4+r*4+l+1]*(x[i*3+l]-center[a*3+l]);
        out[i*dim+r]+=s;
    }
}
extern "C" __global__ void graph_forward(int m,const int* edges,const real* weight,const real* q,real* out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=m*3)return;int e=i/3,c=i%3;
    out[i]=weight[e]*(q[3*edges[2*e]+c]-q[3*edges[2*e+1]+c]);
}
extern "C" __global__ void graph_adjoint(int m,const int* edges,const real* weight,const real* y,real* out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=m*3)return;int e=i/3,c=i%3;real v=weight[e]*y[i];
    atomicAdd(out+3*edges[2*e]+c,v);atomicAdd(out+3*edges[2*e+1]+c,-v);
}
__device__ __forceinline__ double pair_trace(real x,real y,real z,real e2,real sk,real se) {
    real F[12];eval_f(x,y,z,e2,sk,se,F);double s=0;
    #pragma unroll
    for(int k=0;k<12;k++)s+=double(F[k])*double(F[k]);return s;
}
extern "C" __global__ void trace_near(int n,const real* x,const int* leaf,const int* ptr,const int* col,const int* start,const int* end,real e2,real sk,real se,int direct,double* result) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;double s=0;
    if(direct) {
        for(int j=0;j<n;j++)s+=pair_trace(x[3*i]-x[3*j],x[3*i+1]-x[3*j+1],x[3*i+2]-x[3*j+2],e2,sk,se);
    } else {
        int a=leaf[i];for(int p=ptr[a];p<ptr[a+1];p++)for(int j=start[col[p]];j<end[col[p]];j++)
            s+=pair_trace(x[3*i]-x[3*j],x[3*i+1]-x[3*j+1],x[3*i+2]-x[3*j+2],e2,sk,se);
    }
    result[i]=s;
}
extern "C" __global__ void trace_far(int count,const int* aa,const int* bb,const int* start,const int* end,const real* center,const double* stats,real e2,real sk,real se,double* result) {
    int p=blockDim.x*blockIdx.x+threadIdx.x;if(p>=count)return;int a=aa[p],b=bb[p];
    double na=end[a]-start[a],nb=end[b]-start[b],s=0;real F[12],D[36];
    eval_fd(center[3*a]-center[3*b],center[3*a+1]-center[3*b+1],center[3*a+2]-center[3*b+2],e2,sk,se,F,D);
    #pragma unroll
    for(int k=0;k<12;k++) {
        s+=na*nb*double(F[k])*F[k];
        #pragma unroll
        for(int l=0;l<3;l++) {
            s+=2*double(F[k])*D[l*12+k]*(nb*stats[a*12+l]-na*stats[b*12+l]);
            #pragma unroll
            for(int m=0;m<3;m++)s+=double(D[l*12+k])*D[m*12+k]*(nb*stats[a*12+3+3*l+m]+na*stats[b*12+3+3*l+m]-stats[a*12+l]*stats[b*12+m]-stats[b*12+l]*stats[a*12+m]);
        }
    }
    result[p]=2*s;
}
// Column squared norms of the SAME first-order block operator. Far blocks
// give quadratic polynomials in the source offset; shift them down the tree.
extern "C" __global__ void diagonal_far(int nn,const int* ptr,const int* col,const int* start,const int* end,const real* center,const double* stats,real e2,real sk,real se,double* poly) {
    int a=blockDim.x*blockIdx.x+threadIdx.x;if(a>=nn)return;double s[39]={0};
    for(int p=ptr[a];p<ptr[a+1];p++) {
        int b=col[p];double nb=end[b]-start[b];real F[12],D[36];
        eval_fd(center[3*b]-center[3*a],center[3*b+1]-center[3*a+1],center[3*b+2]-center[3*a+2],e2,sk,se,F,D);
        for(int c=0;c<3;c++)for(int r=0;r<4;r++) {
            double f=F[r*3+c];s[c*13]+=nb*f*f;
            for(int l=0;l<3;l++) {
                double dl=D[l*12+r*3+c];s[c*13]+=2*f*dl*stats[b*12+l];
                s[c*13+1+l]-=2*nb*f*dl;
                for(int m=0;m<3;m++) {
                    double dm=D[m*12+r*3+c];
                    s[c*13]+=dl*dm*stats[b*12+3+3*l+m];
                    s[c*13+1+l]-=2*dl*dm*stats[b*12+m];
                    s[c*13+4+3*l+m]+=nb*dl*dm;
                }
            }
        }
    }
    for(int k=0;k<39;k++)poly[a*39+k]=s[k];
}
extern "C" __global__ void diagonal_down(int count,const int* ids,const int* parent,const real* center,double* poly) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=count)return;int a=ids[i],b=parent[a];if(b<0)return;
    double d[3];for(int l=0;l<3;l++)d[l]=double(center[3*a+l])-center[3*b+l];
    for(int c=0;c<3;c++) {
        const double* src=poly+b*39+c*13;double* dst=poly+a*39+c*13;double v=src[0];
        for(int l=0;l<3;l++) {
            v+=src[1+l]*d[l];double g=src[1+l];
            for(int m=0;m<3;m++) {
                v+=d[l]*src[4+3*l+m]*d[m];g+=(src[4+3*l+m]+src[4+3*m+l])*d[m];
                dst[4+3*l+m]+=src[4+3*l+m];
            }
            dst[1+l]+=g;
        }
        dst[0]+=v;
    }
}
extern "C" __global__ void diagonal_near(int n,const real* x,const int* leaf,const int* ptr,const int* col,const int* start,const int* end,real e2,real sk,real se,int direct,double* out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;double s[3]={0,0,0};
    int a=direct?0:leaf[i],np=direct?1:ptr[a+1]-ptr[a];
    for(int p=0;p<np;p++) {
        int lo=direct?0:start[col[ptr[a]+p]],hi=direct?n:end[col[ptr[a]+p]];
        for(int j=lo;j<hi;j++) {
            real F[12];eval_f(x[3*i]-x[3*j],x[3*i+1]-x[3*j+1],x[3*i+2]-x[3*j+2],e2,sk,se,F);
            for(int c=0;c<3;c++)for(int r=0;r<4;r++)s[c]+=double(F[r*3+c])*F[r*3+c];
        }
    }
    for(int c=0;c<3;c++)out[3*i+c]=s[c];
}
extern "C" __global__ void diagonal_evaluate(int n,const real* x,const int* leaf,const real* center,const double* poly,double* out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;int a=leaf[i];double d[3];
    for(int l=0;l<3;l++)d[l]=double(x[3*i+l])-center[3*a+l];
    for(int c=0;c<3;c++) {
        const double* p=poly+a*39+c*13;double v=p[0];
        for(int l=0;l<3;l++) {
            v+=p[1+l]*d[l];for(int m=0;m<3;m++)v+=p[4+3*l+m]*d[l]*d[m];
        }
        out[3*i+c]+=v;
    }
}
