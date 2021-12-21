Welcome to the buddy-mlir wiki!
working on conv optimization passes with vectorization and riscv-v or later riscv-p extension.

- conv_2d_nhwc_hwcf
- conv_2d_nchw_fchw
- dw_conv_2d_nhwc
- pw_conv_2d_nhwc_hwcf
1. self-written pass transfer to matmul --> use mlir vectorization --> self-written pass transfer to x86vec|rvv|rvp.
2. use CBSM transfer algo to vectorized form --> self-written pass transfer to x86vec|rvv|rvp.