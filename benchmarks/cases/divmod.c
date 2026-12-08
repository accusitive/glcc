#include <stdio.h>
int main(void){ long long s=0,t=0;
 for(int i=1;i<120000000;i++){ s+=i%1000; t+=i/7; }
 printf("%lld %lld\n",s,t); return 0; }
