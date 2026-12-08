#include <stdio.h>
#include <string.h>
static unsigned char sieve[1<<22];
int main(void){ long long total=0;
 for(int r=0;r<80;r++){ memset(sieve,1,sizeof sieve);
  for(int i=2;(long long)i*i<(1<<22);i++) if(sieve[i]) for(int j=i*i;j<(1<<22);j+=i) sieve[j]=0;
  for(int i=2;i<(1<<22);i++) total+=sieve[i]; }
 printf("%lld\n",total); return 0; }
