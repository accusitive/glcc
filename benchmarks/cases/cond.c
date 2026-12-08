#include <stdio.h>
static int a[1<<16];
int main(void){ for(int i=0;i<65536;i++)a[i]=i*2654435761u>>8;
 long long s=0;
 for(int r=0;r<3000;r++) for(int i=0;i<65536;i++){ int x=a[i]; s += (x>1000000)? x*3 : x+7; s += (x&1)? 1 : -1; }
 printf("%lld\n",s); return 0; }
