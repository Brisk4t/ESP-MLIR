/* ref_ops.h - every reference kernel the benchmark covers, in plain C.
 *
 * Listed per kernel group as X(op): the reference is ref_op and its PIE twin
 * pie_op (pie/pie_<group>.h). REF_OP_LIST is all groups.
 */
#ifndef REF_OPS_H
#define REF_OPS_H

#include "ref_act.h"
#include "ref_attn.h"
#include "ref_conv.h"
#include "ref_kron.h"
#include "ref_norm.h"
#include "ref_quant.h"

#define REF_OPS_CONV(X)  X(conv3x3_s2) X(dwconv9)
#define REF_OPS_ACT(X)   X(silu_inplace) X(gate_sigmoid) X(glu)
#define REF_OPS_NORM(X)  X(rms_unit) X(zc_norm)
#define REF_OPS_ATTN(X)  X(attn_full) X(attn_cached) X(attn_cross)
#define REF_OPS_KRON(X)  X(kron)
#define REF_OPS_QUANT(X) X(fwht) X(q8_block_dots) X(q8_prepare) X(q8_gemm)

#define REF_OP_LIST(X)                                                         \
    REF_OPS_CONV(X) REF_OPS_ACT(X) REF_OPS_NORM(X) REF_OPS_ATTN(X)             \
    REF_OPS_KRON(X) REF_OPS_QUANT(X)

#endif /* REF_OPS_H */
