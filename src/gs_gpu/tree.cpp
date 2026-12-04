// Geometry-only Morton octree and symmetric dual-tree partition.
// Independently implemented; inspired by the CPU-tree/GPU-evaluation design
// used in CAGR/WNNC. No charge-dependent centers or upstream kernels are used.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

struct Node {
    int parent, start, end, depth;
    std::array<int,8> child;
    std::array<double,3> c;
    std::array<double,9> cov;
    double radius;
    bool leaf;
};
struct Tree {
    int n, leaf_size, max_depth, max_pairs;
    double theta;
    std::vector<double> x;
    std::vector<std::pair<uint64_t,int>> order;
    std::vector<Node> nodes;
    std::vector<int> arrays[11];
    std::vector<double> doubles[3];
    int64_t near_work=0;

    int build(int start, int end, int depth, int parent) {
        int id=int(nodes.size());
        Node a{}; a.parent=parent; a.start=start; a.end=end; a.depth=depth;
        a.child.fill(-1); a.leaf=(end-start<=leaf_size || depth==max_depth);
        for(int j=start;j<end;j++) for(int k=0;k<3;k++) a.c[k]+=x[3*j+k];
        for(int k=0;k<3;k++) a.c[k]/=(end-start);
        for(int j=start;j<end;j++) {
            double d[3],r2=0;
            for(int k=0;k<3;k++){d[k]=x[3*j+k]-a.c[k];r2+=d[k]*d[k];}
            a.radius=std::max(a.radius,std::sqrt(r2));
            for(int k=0;k<3;k++) for(int l=0;l<3;l++) a.cov[3*k+l]+=d[k]*d[l];
        }
        if(a.radius==0) a.leaf=true;
        nodes.push_back(a);
        if(!a.leaf) {
            int begin=start,shift=3*(max_depth-depth-1);
            while(begin<end) {
                int oct=int((order[begin].first>>shift)&7),stop=begin+1;
                while(stop<end && int((order[stop].first>>shift)&7)==oct) stop++;
                int ch=build(begin,stop,depth+1,id);
                nodes[id].child[oct]=ch;begin=stop;
            }
        }
        return id;
    }
    void pairs(int a,int b) {
        const Node &u=nodes[a],&v=nodes[b];
        if(a==b && !u.leaf) {
            for(int i=0;i<8;i++) if(u.child[i]>=0)
                for(int j=i;j<8;j++) if(u.child[j]>=0) pairs(u.child[i],u.child[j]);
            return;
        }
        double dist=0;
        for(int k=0;k<3;k++) dist+=(u.c[k]-v.c[k])*(u.c[k]-v.c[k]);
        bool far=(a!=b && theta>0 && u.radius+v.radius < theta*std::sqrt(dist));
        if(far || (u.leaf && v.leaf)) {
            int slot=far?7:9;
            if(arrays[7].size()+arrays[9].size()>=size_t(max_pairs))
                throw std::runtime_error("Tree interaction budget exceeded; increase --max-pairs, theta or leaf-size.");
            arrays[slot].push_back(a);arrays[slot+1].push_back(b);
            if(!far) near_work+=int64_t(u.end-u.start)*(v.end-v.start)*(a==b?1:2);
        } else if(!u.leaf && (v.leaf || u.radius>=v.radius)) {
            for(int ch:u.child) if(ch>=0) pairs(ch,b);
        } else {
            for(int ch:v.child) if(ch>=0) pairs(a,ch);
        }
    }
    Tree(const double* input,int N,int leaf,int depth,double th,int budget):
        n(N),leaf_size(leaf),max_depth(depth),max_pairs(budget),theta(th) {
        if(N<2 || leaf<1 || depth<1 || depth>20 || th<0 || th>=1 || budget<1)
            throw std::runtime_error("Invalid octree parameters");
        double lo[3],hi[3];
        for(int k=0;k<3;k++) lo[k]=hi[k]=input[k];
        for(int i=0;i<N;i++) for(int k=0;k<3;k++) {
            double value=input[3*i+k];
            if(!std::isfinite(value)) throw std::runtime_error("Nonfinite input");
            lo[k]=std::min(lo[k],value);hi[k]=std::max(hi[k],value);
        }
        double extent=std::max({hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]});
        if(extent<=0) throw std::runtime_error("Zero extent cloud");
        uint32_t bins=uint32_t(1)<<depth;order.resize(N);x.resize(3*N);
        for(int i=0;i<N;i++) {
            uint32_t q[3];uint64_t key=0;
            for(int k=0;k<3;k++) q[k]=std::min(bins-1,uint32_t((input[3*i+k]-lo[k])/extent*bins));
            for(int b=0;b<depth;b++) for(int k=0;k<3;k++) key|=uint64_t((q[k]>>b)&1)<<(3*b+k);
            order[i]={key,i};
        }
        std::sort(order.begin(),order.end());arrays[0].resize(N);arrays[6].resize(N);
        for(int i=0;i<N;i++) {
            arrays[0][i]=order[i].second;
            for(int k=0;k<3;k++) x[3*i+k]=input[3*order[i].second+k];
        }
        build(0,N,0,-1);pairs(0,0);
        for(int i=0;i<int(nodes.size());i++) {
            const Node &a=nodes[i];
            arrays[1].push_back(a.parent);
            for(int ch:a.child) arrays[2].push_back(ch);
            arrays[3].push_back(a.start);arrays[4].push_back(a.end);arrays[5].push_back(a.depth);
            for(double c:a.c) doubles[0].push_back(c);
            doubles[1].push_back(a.radius);
            for(double c:a.cov) doubles[2].push_back(c);
            if(a.leaf) for(int j=a.start;j<a.end;j++) arrays[6][j]=i;
        }
    }
};
extern "C" {
void* gs_tree_build(const double* x,int n,int leaf,int depth,double theta,int budget,char* error,int cap) {
    try{return new Tree(x,n,leaf,depth,theta,budget);}
    catch(const std::exception& e){std::strncpy(error,e.what(),cap-1);error[cap-1]=0;return nullptr;}
}
int64_t gs_tree_size(void* p,int id) {
    auto& t=*static_cast<Tree*>(p);
    if(id<11)return t.arrays[id].size();
    if(id<14)return t.doubles[id-11].size();
    return t.near_work;
}
const int* gs_tree_int(void* p,int id){return static_cast<Tree*>(p)->arrays[id].data();}
const double* gs_tree_double(void* p,int id){return static_cast<Tree*>(p)->doubles[id].data();}
void gs_tree_free(void* p){delete static_cast<Tree*>(p);}
}
