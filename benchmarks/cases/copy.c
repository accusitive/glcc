#include <stdio.h>
static unsigned char src[1<<16], dst[1<<16];
int main(void){ for(int i=0;i<65536;i++)src[i]=i*7;
 for(int r=0;r<30000;r++){ for(int i=0;i<65536;i++)dst[i]=src[i]; }
 long long s=0; for(int i=0;i<65536;i++)s+=dst[i]; printf("%lld\n",s); return 0; }
