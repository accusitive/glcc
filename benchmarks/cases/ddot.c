#include <stdio.h>
static double x[1<<16], y[1<<16];
int main(void){ for(int i=0;i<65536;i++){x[i]=i*0.001;y[i]=i*0.5;}
 double s=0; for(int r=0;r<3000;r++){ double t=0; for(int i=0;i<65536;i++) t+=x[i]*y[i]; s+=t; }
 printf("%f\n",s); return 0; }
