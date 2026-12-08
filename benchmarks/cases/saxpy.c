#include <stdio.h>
static float x[1<<16], y[1<<16];
int main(void){ for(int i=0;i<65536;i++){x[i]=i*0.001f;y[i]=i*0.5f;}
 for(int r=0;r<4000;r++) for(int i=0;i<65536;i++) y[i]+=1.5f*x[i];
 double s=0; for(int i=0;i<65536;i++) s+=y[i]; printf("%f\n",s); return 0; }
