#include "ref_math.h"

/* fp16 -> float for any input, one case per kind of exponent. */
float ref_f16_slow(uint16_t half)
{
    uint32_t sign     = (uint32_t)(half & 0x8000u) << 16;
    uint32_t exponent = (half >> 10) & 0x1Fu;
    uint32_t mantissa = half & 0x3FFu;
    uint32_t bits;
    float    value;

    if (exponent == 0 && mantissa == 0) {
        bits = sign;                            /* +-0 */
    }
    else if (exponent == 0) {
        exponent = 127 - 15 + 1;                /* subnormal: renormalise */
        while ((mantissa & 0x400u) == 0) {
            mantissa <<= 1;
            exponent--;
        }
        bits = sign | (exponent << 23) | ((mantissa & 0x3FFu) << 13);
    }
    else if (exponent == 0x1F) {
        bits = sign | 0x7F800000u | (mantissa << 13);   /* inf / NaN */
    }
    else {
        bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    memcpy(&value, &bits, 4);
    return value;
}
