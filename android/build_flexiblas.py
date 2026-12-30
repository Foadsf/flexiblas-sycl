#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""FlexiBLAS (without LAPACK) for an arm64 phone, no Fortran compiler for the phone needed.
CMake configures on the PC, the C files of the library are compiled with the NDK, and OpenBLAS takes the place of
the Fortran reference BLAS as NETLIB fallback.   build_flexiblas.py CONFIGURED_DIR OPENBLAS.a OUT"""
import concurrent.futures as cf, glob, json, os, re, shlex, subprocess, sys
host, oblas, out = map(os.path.abspath, sys.argv[1:4])
ndk = os.environ.get('NDK', os.path.expanduser('~/Android/Sdk/ndk/28.2.13676358')) + '/toolchains/llvm/prebuilt/linux-x86_64'
cc = ndk + '/bin/aarch64-linux-android33-clang'
omp = glob.glob(ndk + '/lib/clang/*/lib/linux/aarch64/libomp.so')[0]
objs = {}
def compile1(x):
    t = re.search(r'-o \S+?/CMakeFiles/([^/]+)\.dir', x['command']).group(1)
    if t not in ('cscutils_src', 'flexiblas', 'flexiblas_mgmt', 'flexiblas_api') or not x['file'].endswith('.c'): return
    o = f"{out}/obj/{t}/{x['file'].replace('/', '_')}.o"; os.makedirs(os.path.dirname(o), exist_ok=True)
    keep = [a for a in shlex.split(x['command']) if a[:2] in ('-D', '-I') or a.startswith(('-std', '-O', '-fPIC'))]
    r = subprocess.run([cc, *keep, '-w', '-Werror=implicit-function-declaration', '-c', x['file'], '-o', o], capture_output=True, text=True)
    return t, o, x['file'], r.returncode, r.stderr
with cf.ThreadPoolExecutor(8) as ex: res = [r for r in ex.map(compile1, json.load(open(host + '/compile_commands.json'))) if r]
bad = [r for r in res if r[3]]
for r in bad: print(r[2].split('/flexiblas/')[-1], '\n'.join(r[4].splitlines()[:6]))
print(len(res) - len(bad), 'compiled,', len(bad), 'failed')
if bad: sys.exit(1)
for r in res: objs.setdefault(r[0], []).append(r[1])
lib = out + '/lib'; os.makedirs(lib + '/flexiblas', exist_ok=True); os.makedirs(out + '/etc/flexiblasrc.d', exist_ok=True)
def link(name, *a): subprocess.run([cc, '-shared', '-o', f'{lib}/{name}', '-Wl,-soname,' + os.path.basename(name), '-L' + lib, *a], check=True)
link('libflexiblas_mgmt.so', *objs['flexiblas_mgmt'], *objs['cscutils_src'], '-ldl', '-lm')
link('libflexiblas.so', *objs['flexiblas'], *objs['cscutils_src'], '-lflexiblas_mgmt', '-ldl', '-lm')
link('libflexiblas_api.so', *objs['flexiblas_api'], '-lflexiblas', '-lflexiblas_mgmt')
link('flexiblas/libflexiblas_netlib.so', '-Wl,--whole-archive', oblas, '-Wl,--no-whole-archive', omp, '-lm')
subprocess.run(['cp', omp, lib + '/'], check=True)
open(out + '/etc/flexiblasrc.d/NETLIB.conf', 'w').write('[NETLIB]\nlibrary = libflexiblas_netlib.so\n')
