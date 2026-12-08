#include <stdio.h>
#define N 256
static float a[N][N], b[N][N];
int main(void){ for(int i=0;i<N;i++)for(int j=0;j<N;j++)a[i][j]=i+j;
 for(int r=0;r<400;r++){ for(int i=1;i<N-1;i++)for(int j=1;j<N-1;j++)
   b[i][j]=0.25f*(a[i-1][j]+a[i+1][j]+a[i][j-1]+a[i][j+1]);
  for(int i=0;i<N;i++)for(int j=0;j<N;j++)a[i][j]=b[i][j]; }
 double s=0; for(int i=0;i<N;i++)for(int j=0;j<N;j++)s+=a[i][j]; printf("%f\n",s); return 0; }
