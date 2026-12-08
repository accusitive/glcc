#include <stdio.h>
typedef struct { double x,y,z,vx,vy,vz; } Body;
static Body b[64];
int main(void){ for(int i=0;i<64;i++){b[i].x=i*0.1;b[i].y=i*0.2;b[i].z=0;b[i].vx=0.01*i;b[i].vy=0;b[i].vz=0;}
 for(int step=0;step<20000;step++) for(int i=0;i<64;i++) for(int j=0;j<64;j++){ if(i==j)continue;
   double dx=b[j].x-b[i].x, dy=b[j].y-b[i].y, dz=b[j].z-b[i].z;
   double d2=dx*dx+dy*dy+dz*dz+1e-9, d=1.0/(d2*1.0);
   b[i].vx+=dx*d*0.001; b[i].vy+=dy*d*0.001; b[i].vz+=dz*d*0.001; }
 double s=0; for(int i=0;i<64;i++)s+=b[i].vx+b[i].vy+b[i].vz; printf("%f\n",s); return 0; }
