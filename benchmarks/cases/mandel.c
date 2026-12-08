#include <stdio.h>
int main(void){ long long total=0;
 for(int r=0;r<60;r++) for(int py=0;py<512;py++) for(int px=0;px<512;px++){
  double x0=(px-384.0)/384.0, y0=(py-256.0)/256.0, x=0,y=0; int it=0;
  while(x*x+y*y<=4.0 && it<100){ double t=x*x-y*y+x0; y=2*x*y+y0; x=t; it++; }
  total+=it; }
 printf("%lld\n",total); return 0; }
