#include <stdio.h>
#define N 192
static double A[N][N], B[N][N], C[N][N];
int main(void){ for(int i=0;i<N;i++)for(int j=0;j<N;j++){A[i][j]=i*0.01+j;B[i][j]=i-j*0.02;}
 for(int r=0;r<40;r++){ for(int i=0;i<N;i++)for(int j=0;j<N;j++){double s=0;for(int k=0;k<N;k++)s+=A[i][k]*B[k][j];C[i][j]=s;} }
 double s=0; for(int i=0;i<N;i++)for(int j=0;j<N;j++)s+=C[i][j]; printf("%f\n",s); return 0; }
