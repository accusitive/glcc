/* Minimal hosted <complex.h> for environments without a filesystem
 * (the wasm explorer); see embedded.rs. Declarations only. */
#ifndef __GLCC_EMBEDDED_COMPLEX_H
#define __GLCC_EMBEDDED_COMPLEX_H

#if !defined(__STDC_VERSION__) || __STDC_VERSION__ < 202311L
#define complex _Complex
#endif

#define _Complex_I ((float _Complex)(1.0fi))
#define real(z) __real__(z)
#define imag(z) __imag__(z)
double cabs(double _Complex z);
float cabsf(float _Complex z);
long double cabsl(long double _Complex z);
double _Complex cexp(double _Complex z);
double _Complex clog(double _Complex z);
double _Complex csqrt(double _Complex z);
double _Complex cpow(double _Complex x, double _Complex y);
double _Complex csin(double _Complex z);
double _Complex ccos(double _Complex z);
double _Complex ctan(double _Complex z);

#endif
