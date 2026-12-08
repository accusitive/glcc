/* Minimal hosted <math.h> for environments without a filesystem
 * (the wasm explorer); see embedded.rs. Declarations only, plus the
 * classification macros over glcc's __builtin_is* forms. */
#ifndef __GLCC_EMBEDDED_MATH_H
#define __GLCC_EMBEDDED_MATH_H

#define HUGE_VAL __builtin_huge_val()
#define HUGE_VALF __builtin_huge_valf()
#define HUGE_VALL __builtin_huge_vall()
#define INFINITY __builtin_inf()
#define NAN __builtin_nan("")

#define FP_INFINITE 1
#define FP_NAN 2
#define FP_ZERO 3
#define FP_SUBNORMAL 4
#define FP_NORMAL 5

#define isfinite(x) __builtin_isfinite(x)
#define isinf(x) __builtin_isinf(x)
#define isnan(x) __builtin_isnan(x)
#define isnormal(x) (__builtin_isfinite(x) && (x) == (x) && (x) != 0.0)

double fabs(double x);
float fabsf(float x);
long double fabsl(long double x);
double sqrt(double x);
float sqrtf(float x);
long double sqrtl(long double x);
double pow(double x, double y);
float powf(float x, float y);
long double powl(long double x, long double y);
double exp(double x);
float expf(float x);
long double expl(long double x);
double exp2(double x);
double log(double x);
float logf(float x);
long double logl(long double x);
double log2(double x);
double log10(double x);
float log10f(float x);
double sin(double x);
float sinf(float x);
long double sinl(long double x);
double cos(double x);
float cosf(float x);
long double cosl(long double x);
double tan(double x);
float tanf(float x);
long double tanl(long double x);
double asin(double x);
double acos(double x);
double atan(double x);
double atan2(double y, double x);
double sinh(double x);
double cosh(double x);
double tanh(double x);
double hypot(double x, double y);
double ceil(double x);
float ceilf(float x);
long double ceill(long double x);
double floor(double x);
float floorf(float x);
long double floorl(long double x);
double trunc(double x);
double round(double x);
double fmod(double x, double y);
float fmodf(float x, float y);
long double fmodl(long double x, long double y);
double remainder(double x, double y);
double fmax(double x, double y);
double fmin(double x, double y);
double ldexp(double x, int exp);
double frexp(double x, int *exp);
double modf(double x, double *iptr);

enum {
    FP_ILOGB0 = -2147483648,
    FP_ILOGBNAN = 2147483647
};
int ilogb(double x);
int ilogbf(float x);
int ilogbl(long double x);
double copysign(double x, double y);
float copysignf(float x, float y);
double scalbn(double x, int n);
double nextafter(double x, double y);

#endif
