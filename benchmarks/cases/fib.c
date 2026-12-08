#include <stdio.h>
static long f(int n){ return n<2?n:f(n-1)+f(n-2); }
int main(void){ long long s=0; for(int r=0;r<20;r++) s+=f(34); printf("%lld\n",s); return 0; }
