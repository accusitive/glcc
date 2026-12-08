#include <stdio.h>
static int a[2048];
static unsigned rng=12345;
static unsigned rnd(void){ rng=rng*1664525u+1013904223u; return rng>>8; }
static void qs(int lo,int hi){ while(lo<hi){ int p=a[(lo+hi)/2], i=lo, j=hi;
 while(i<=j){ while(a[i]<p)i++; while(a[j]>p)j--; if(i<=j){int t=a[i];a[i]=a[j];a[j]=t;i++;j--;} }
 if(j-lo<hi-i){ if(lo<j)qs(lo,j); lo=i; } else { if(i<hi)qs(i,hi); hi=j; } } }
int main(void){ long long s=0;
 for(int r=0;r<1500;r++){ for(int i=0;i<2048;i++)a[i]=rnd()%100000; qs(0,2047); s+=a[1000]+a[2047]; }
 printf("%lld\n",s); return 0; }
