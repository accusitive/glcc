#include <stdio.h>
static unsigned char buf[1<<16];
int main(void){ for(int i=0;i<65536;i++)buf[i]=i*31+7; unsigned long h=1469598103934665603UL;
 for(int r=0;r<3000;r++) for(int i=0;i<65536;i++){ h^=buf[i]; h*=1099511628211UL; }
 printf("%lu\n",h); return 0; }
