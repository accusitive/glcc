#include <stdio.h>
#include <stdlib.h>
static int a[1<<16], b[1<<16];
int main(void){ for(int i=0;i<65536;i++){a[i]=i*3+1;b[i]=i-7;} long long s=0;
 for(int r=0;r<2000;r++){ long long t=0; for(int i=0;i<65536;i++) t+=(long long)a[i]*b[i]; s+=t; }
 printf("%lld\n",s); return 0; }
