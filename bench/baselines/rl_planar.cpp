// planar core of robot_localization 3.8 (predict and correct of ekf.cpp with two_d_mode) plus an RTS pass over its own moments
#include <cmath>
#include <cstring>
#include <vector>
const int N=8;
typedef double M[N][N];
struct F{ double x[N];M P;double Q[N]; };
struct St{ double x[N];M P;double xp[N];M Pp;M A; };
static double wrap(double a){ return std::atan2(std::sin(a),std::cos(a)); }
static void predict(F&f,double dt,M A){
  double c=std::cos(f.x[2]),s=std::sin(f.x[2]),h=0.5*dt*dt; std::memset(A,0,sizeof(M));
  for(int i=0;i<N;i++)A[i][i]=1;
  double vx=f.x[3],vy=f.x[4],ax=f.x[6],ay=f.x[7];
  A[0][3]=c*dt;A[0][4]=-s*dt;A[0][6]=c*h;A[0][7]=-s*h; A[1][3]=s*dt;A[1][4]=c*dt;A[1][6]=s*h;A[1][7]=c*h; A[2][5]=dt;A[3][6]=dt;A[4][7]=dt;
  double n[N]; for(int i=0;i<N;i++){n[i]=0;for(int j=0;j<N;j++)n[i]+=A[i][j]*f.x[j];}
  A[0][2]=(-s*vx-c*vy)*dt+(-s*ax-c*ay)*h; A[1][2]=(c*vx-s*vy)*dt+(c*ax-s*ay)*h;
  std::memcpy(f.x,n,sizeof n);
  M T;
  for(int i=0;i<N;i++)for(int j=0;j<N;j++){T[i][j]=0;for(int k=0;k<N;k++)T[i][j]+=A[i][k]*f.P[k][j];}
  for(int i=0;i<N;i++)for(int j=0;j<N;j++){double v=0;for(int k=0;k<N;k++)v+=T[i][k]*A[j][k];f.P[i][j]=v+(i==j?dt*f.Q[i]:0);}
}
static bool correct(F&f,const int*id,int m,const double*z,const double*R,double gate){
  double S[3][3],I[3][3],r[3]; for(int i=0;i<m;i++){r[i]=z[i]-f.x[id[i]]; for(int j=0;j<m;j++)S[i][j]=f.P[id[i]][id[j]]+(i==j?R[i]:0);}
  if(m==1)I[0][0]=1/S[0][0];
  else if(m==2){double d=S[0][0]*S[1][1]-S[0][1]*S[1][0];I[0][0]=S[1][1]/d;I[1][1]=S[0][0]/d;I[0][1]=-S[0][1]/d;I[1][0]=-S[1][0]/d;}
  else{double d=0;for(int i=0;i<3;i++)d+=S[0][i]*(S[1][(i+1)%3]*S[2][(i+2)%3]-S[1][(i+2)%3]*S[2][(i+1)%3]);
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)I[j][i]=(S[(i+1)%3][(j+1)%3]*S[(i+2)%3][(j+2)%3]-S[(i+1)%3][(j+2)%3]*S[(i+2)%3][(j+1)%3])/d;}
  double q=0;for(int i=0;i<m;i++)for(int j=0;j<m;j++)q+=r[i]*I[i][j]*r[j]; if(q>=gate*gate)return false;
  double K[N][3];for(int i=0;i<N;i++)for(int j=0;j<m;j++){K[i][j]=0;for(int k=0;k<m;k++)K[i][j]+=f.P[i][id[k]]*I[k][j];}
  for(int i=0;i<N;i++)for(int j=0;j<m;j++)f.x[i]+=K[i][j]*r[j];
  M G;for(int i=0;i<N;i++)for(int j=0;j<N;j++)G[i][j]=(i==j);for(int i=0;i<N;i++)for(int j=0;j<m;j++)G[i][id[j]]-=K[i][j];
  M T;for(int i=0;i<N;i++)for(int j=0;j<N;j++){T[i][j]=0;for(int k=0;k<N;k++)T[i][j]+=G[i][k]*f.P[k][j];}
  for(int i=0;i<N;i++)for(int j=0;j<N;j++){double v=0;for(int k=0;k<N;k++)v+=T[i][k]*G[j][k];for(int k=0;k<m;k++)v+=K[i][k]*R[k]*K[j][k];f.P[i][j]=v;}
  return true;
}
// FilterBase::processMeasurement: the first measurement is not a correction, it sets the entries it measures
static void start(F&f,const int*id,int m,const double*z,const double*R){
  for(int i=0;i<m;i++){f.x[id[i]]=z[i];for(int j=0;j<m;j++)f.P[id[i]][id[j]]=i==j?R[i]:0;}
}
static bool inv(const M A,M I){double a[N][2*N];for(int i=0;i<N;i++)for(int j=0;j<N;j++){a[i][j]=A[i][j];a[i][N+j]=i==j;}
  for(int c=0;c<N;c++){int p=c;for(int r=c+1;r<N;r++)if(std::fabs(a[r][c])>std::fabs(a[p][c]))p=r;if(std::fabs(a[p][c])<1e-300)return false;if(p!=c)for(int j=0;j<2*N;j++)std::swap(a[p][j],a[c][j]);
    double d=a[c][c];for(int j=0;j<2*N;j++)a[c][j]/=d;for(int r=0;r<N;r++)if(r!=c){double f=a[r][c];if(f)for(int j=0;j<2*N;j++)a[r][j]-=f*a[c][j];}}
  for(int i=0;i<N;i++)for(int j=0;j<N;j++)I[i][j]=a[i][N+j];return true;}
// ev: t,kind(0 twist,1 gps),a,b,c ; outf/outs: x y per event, filtered and smoothed. yaw is kept unwrapped (no absolute yaw is fused)
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT int run(const double*ev,int n,const double*x0,const double*P0,const double*Q,const double*Rt,double wz_imu_var,double Rg,double gate_g,double gate_t,double*outf,double*outs){
  F f; std::memset(&f,0,sizeof f); for(int i=0;i<N;i++){f.x[i]=x0[i];f.P[i][i]=P0[i];f.Q[i]=Q[i];}
  std::vector<St> S(n); double t=ev[0]; int tw[3]={3,4,5},g[2]={0,1},w[1]={5}; int rej=0;
  for(int k=0;k<n;k++){const double*e=ev+5*k; double dt=e[0]-t; M A; if(dt>0){predict(f,dt,A);t=e[0];}else{std::memset(A,0,sizeof A);for(int i=0;i<N;i++)A[i][i]=1;}
    std::memcpy(S[k].xp,f.x,sizeof f.x);std::memcpy(S[k].Pp,f.P,sizeof f.P);std::memcpy(S[k].A,A,sizeof A);
    if(e[1]==0){if(k)correct(f,tw,3,e+2,Rt,gate_t);else start(f,tw,3,e+2,Rt); if(wz_imu_var>0)correct(f,w,1,e+4,&wz_imu_var,1e9);}
    else{double R[2]={Rg,Rg}; if(!k)start(f,g,2,e+2,R);else if(!correct(f,g,2,e+2,R,gate_g))rej++;}
    std::memcpy(S[k].x,f.x,sizeof f.x);std::memcpy(S[k].P,f.P,sizeof f.P); outf[2*k]=f.x[0];outf[2*k+1]=f.x[1];}
  double xs[N];std::memcpy(xs,S[n-1].x,sizeof xs);outs[2*(n-1)]=xs[0];outs[2*(n-1)+1]=xs[1];
  for(int k=n-2;k>=0;k--){
    if(ev[5*(k+1)]-ev[5*k]<=0 && k+1<n){ // zero-length step: gain is identity
      double xn[N];for(int r=0;r<N;r++)xn[r]=S[k].x[r]+(xs[r]-S[k+1].xp[r]);std::memcpy(xs,xn,sizeof xs);}
    else{M I,T,G; if(!inv(S[k+1].Pp,I))return -1;
      for(int r=0;r<N;r++)for(int c=0;c<N;c++){T[r][c]=0;for(int j=0;j<N;j++)T[r][c]+=S[k].P[r][j]*S[k+1].A[c][j];}
      for(int r=0;r<N;r++)for(int c=0;c<N;c++){double v=0;for(int j=0;j<N;j++)v+=T[r][j]*I[j][c];G[r][c]=v;}
      double xn[N];for(int r=0;r<N;r++){xn[r]=S[k].x[r];for(int c=0;c<N;c++)xn[r]+=G[r][c]*(xs[c]-S[k+1].xp[c]);}
      std::memcpy(xs,xn,sizeof xs);}
    outs[2*k]=xs[0];outs[2*k+1]=xs[1];}
  return rej;
}
