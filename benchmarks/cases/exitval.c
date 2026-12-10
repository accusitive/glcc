#include <stdio.h>
static double x[1<<16];
int main(void){ for(int i=0;i<65536;i++)x[i]=i*0.001;
 double s=0; long long idx=0;
 for(int r=0;r<3000;r++){ double t=0;
  for(int i=0;i<65536;i++){ t+=x[i]*(i&7); idx=i; }
  s+=t+idx*1e-9; }
 printf("%f %lld\n",s,idx); return 0; }
