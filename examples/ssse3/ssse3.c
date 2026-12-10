/* SSSE3 with glcc: make && make run.
 *
 * _mm_maddubs_epi16 (from <tmmintrin.h>) multiplies pairs of unsigned
 * bytes from one operand by signed bytes from the other, sums each
 * adjacent pair of products, and saturates the result to a signed
 * 16-bit lane — the classic inner-loop step of audio mixing and
 * filtering kernels. Needs an x86-64 CPU with SSSE3.
 */
#include <stdio.h>
#include <tmmintrin.h>

int main(void) {
    /* Unsigned 8-bit samples and signed 8-bit coefficients. */
    const unsigned char samples[16] = {
        200, 100, 255, 128, 64, 32, 10, 20,
        90, 80, 70, 60, 50, 40, 30, 20,
    };
    const signed char coeffs[16] = {
        2, -1, 1, -1, 10, 10, -5, 5,
        3, 3, -2, -2, 127, -128, 1, 0,
    };

    __m128i s = _mm_loadu_si128((const __m128i *)samples);
    __m128i c = _mm_loadu_si128((const __m128i *)coeffs);
    __m128i mixed = _mm_maddubs_epi16(s, c);

    short out[8];
    _mm_storeu_si128((__m128i *)out, mixed);
    for (int i = 0; i < 8; i++)
        printf("lane %d: %d\n", i, out[i]);
    return 0;
}
