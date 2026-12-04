// Off-diagonal entries of each 3x3 column Gram block of the SAME GS operator.
extern "C" __global__ void block_cross_near(int n,const real* x,const int* leaf,const int* ptr,const int* col,const int* start,const int* end,real e2,real sk,real se,int direct,double* out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
    const int cc[3]={0,0,1},dd[3]={1,2,2};double s[3]={0,0,0};
    int a=direct?0:leaf[i],np=direct?1:ptr[a+1]-ptr[a];
    for(int p=0;p<np;p++) {
        int lo=direct?0:start[col[ptr[a]+p]],hi=direct?n:end[col[ptr[a]+p]];
        for(int j=lo;j<hi;j++) {
            real F[12];eval_f(x[3*i]-x[3*j],x[3*i+1]-x[3*j+1],x[3*i+2]-x[3*j+2],e2,sk,se,F);
            for(int k=0;k<3;k++)for(int r=0;r<4;r++)s[k]+=double(F[r*3+cc[k]])*F[r*3+dd[k]];
        }
    }
    for(int k=0;k<3;k++)out[3*i+k]=s[k];
}
extern "C" __global__ void block_cross_far(int nn,const int* ptr,const int* col,const int* start,const int* end,const real* center,const double* stats,real e2,real sk,real se,double* poly) {
    int a=blockDim.x*blockIdx.x+threadIdx.x;if(a>=nn)return;
    const int cc[3]={0,0,1},dd[3]={1,2,2};double s[39]={0};
    for(int p=ptr[a];p<ptr[a+1];p++) {
        int b=col[p];double nb=end[b]-start[b];real F[12],D[36];
        eval_fd(center[3*b]-center[3*a],center[3*b+1]-center[3*a+1],center[3*b+2]-center[3*a+2],e2,sk,se,F,D);
        for(int k=0;k<3;k++)for(int r=0;r<4;r++) {
            int c=cc[k],d=dd[k];double fc=F[r*3+c],fd=F[r*3+d];s[k*13]+=nb*fc*fd;
            for(int l=0;l<3;l++) {
                double cl=D[l*12+r*3+c],dl=D[l*12+r*3+d];
                s[k*13]+=(fc*dl+fd*cl)*stats[b*12+l];
                s[k*13+1+l]-=nb*(fc*dl+fd*cl);
                for(int m=0;m<3;m++) {
                    double cm=D[m*12+r*3+c],dm=D[m*12+r*3+d];
                    s[k*13]+=cl*dm*stats[b*12+3+3*l+m];
                    s[k*13+1+l]-=(cl*dm+dl*cm)*stats[b*12+m];
                    s[k*13+4+3*l+m]+=nb*cl*dm;
                }
            }
        }
    }
    for(int k=0;k<39;k++)poly[a*39+k]=s[k];
}
extern "C" __global__ void block_factor(int n,const double* diag,const double* off,real* invL,int* failures) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
    double a=diag[3*i],d=diag[3*i+1],f=diag[3*i+2];
    double b=off[3*i],c=off[3*i+1],e=off[3*i+2];
    double l00=sqrt(a),l10=b/l00,l20=c/l00,p1=d-l10*l10;
    double l11=sqrt(p1),l21=(e-l20*l10)/l11,p2=f-l20*l20-l21*l21,l22=sqrt(p2);
    if(!(a>0&&p1>0&&p2>0&&isfinite(l22))) {atomicAdd(failures,1);return;}
    invL[6*i]=1/l00;invL[6*i+1]=-l10/(l00*l11);invL[6*i+2]=1/l11;
    invL[6*i+3]=(l10*l21-l20*l11)/(l00*l11*l22);
    invL[6*i+4]=-l21/(l11*l22);invL[6*i+5]=1/l22;
}
extern "C" __global__ void block_apply(int n,const real* invL,const real* v,int adj,real* out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
    const real* b=invL+6*i;real x=v[3*i],y=v[3*i+1],z=v[3*i+2];
    if(adj){out[3*i]=b[0]*x;out[3*i+1]=b[1]*x+b[2]*y;out[3*i+2]=b[3]*x+b[4]*y+b[5]*z;}
    else{out[3*i]=b[0]*x+b[1]*y+b[3]*z;out[3*i+1]=b[2]*y+b[4]*z;out[3*i+2]=b[5]*z;}
}
extern "C" __global__ void block_apply64(int n,const real* invL,const double* v,int adj,double* out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
    const real* b=invL+6*i;double x=v[3*i],y=v[3*i+1],z=v[3*i+2];
    if(adj){out[3*i]=b[0]*x;out[3*i+1]=b[1]*x+b[2]*y;out[3*i+2]=b[3]*x+b[4]*y+b[5]*z;}
    else{out[3*i]=b[0]*x+b[1]*y+b[3]*z;out[3*i+1]=b[2]*y+b[4]*z;out[3*i+2]=b[5]*z;}
}
