#!/bin/sh
# Builds the hook, the Mali engine, the check and the benchmark for an arm64 phone with the Android NDK.
# FLEXIBLAS_SRC, FLEXIBLAS_CONF: FlexiBLAS source and a configured build directory (for the generated headers);
# FLEXIBLAS_PHONE: the phone's libraries; CL_INC: Khronos headers; CL_LIB: a libOpenCL.so to link against.
set -eu
cd "$(dirname "$0")/.."
N=${NDK:-$HOME/Android/Sdk/ndk/28.2.13676358}/toolchains/llvm/prebuilt/linux-x86_64/bin
O=build/android; mkdir -p $O
CC="$N/aarch64-linux-android33-clang -O3 -Wall -fPIC"; F="-L$FLEXIBLAS_PHONE/lib -lflexiblas -lflexiblas_mgmt"
$CC -shared -fopenmp -ffp-contract=fast engine/mali_engine.c -Iengine -I"$CL_INC" "$CL_LIB" -lm -o $O/libmali_engine.so
$CC -shared flexiblas/hook_sycl.c -I"$FLEXIBLAS_SRC/src" -I"$FLEXIBLAS_CONF/include" -I"$FLEXIBLAS_CONF" $F -ldl -o $O/libflexiblas_hook_sycl.so
$CC test/gemm_check.c $F -lm -o $O/gemm_check
$CC test/engine_check.c -Iengine -L$O -lmali_engine -lm -o $O/engine_check
$CC bench/gemm_bench.c $F -lm -o $O/gemm_bench
