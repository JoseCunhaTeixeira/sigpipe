#!/usr/bin/env bash
# SPECFEM2D's mesher and solver built for sigpipe's runs. `python -m sigpipe.specfem2d install`
# runs this script, and so does its Dockerfile: it clones SPECFEM2D's release at its commit
# (checked), fixes its C-PML under attenuation (where the fix applies: 8.1.0's code, its devel's),
# configures it with gfortran and a C and a C++ compiler (its configure checks both;
# and with NVIDIA's CUDA for --cuda's generation; and with Open MPI where its Fortran compiler,
# mpif90, is found, a run then sharing cores, built again without it where it fails with it),
# builds xmeshfem2D and xspecfem2D, and installs them into PREFIX/bin with the record of what
# was built, whether the fix is in too (PREFIX/sigpipe-specfem2d.json). It installs no system
# package: without a tool it needs, it says how to get it and exits with status 2. Bash 3.2 or
# later (macOS's own).
#
#   build.sh --prefix PREFIX --version VERSION --commit COMMIT [--cuda GENERATION] [--jobs N]
set -euo pipefail

prefix="" version="" commit="" cuda="" jobs=1
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) prefix="$2"; shift 2 ;;
    --version) version="$2"; shift 2 ;;
    --commit) commit="$2"; shift 2 ;;
    --cuda) cuda="$2"; shift 2 ;;
    --jobs) jobs="$2"; shift 2 ;;
    *) echo "build.sh: unknown argument $1" >&2; exit 64 ;;
  esac
done
if [ -z "$prefix" ] || [ -z "$version" ] || [ -z "$commit" ]; then
  echo "build.sh: --prefix, --version and --commit are needed" >&2
  exit 64
fi

case "${OSTYPE:-}" in
  msys* | cygwin* | win32*)
    echo "build.sh: on Windows, SPECFEM2D is built in WSL: install WSL (wsl --install), then" \
      "sigpipe and this command inside it" >&2
    exit 2 ;;
esac

# What the build needs, only bash's own commands used until it is found.
absent=""
for tool in gfortran make git; do
  command -v "$tool" > /dev/null 2>&1 || absent="$absent $tool"
done
if command -v gcc > /dev/null 2>&1; then
  c_compiler=gcc
elif command -v cc > /dev/null 2>&1; then
  c_compiler=cc
else
  absent="$absent gcc"
fi
if ! command -v g++ > /dev/null 2>&1 && ! command -v c++ > /dev/null 2>&1 \
  && ! command -v clang++ > /dev/null 2>&1; then
  absent="$absent g++"
fi
if [ -n "$absent" ]; then
  printf '%s\n' \
    "build.sh: SPECFEM2D's build needs a Fortran compiler (gfortran), a C and a C++ compiler," \
    "make and git; these are not on the PATH:$absent. Install them with your system's packages," \
    "then run the install again:" \
    "  Debian, Ubuntu (and Ubuntu in WSL):  sudo apt install gfortran gcc g++ make git" \
    "  Fedora:                              sudo dnf install gcc-gfortran gcc gcc-c++ make git" \
    "  Arch:                                sudo pacman -S gcc-fortran gcc make git" \
    "  macOS (Homebrew):                    brew install gcc make git   (its gcc holds gfortran)" \
    >&2
  exit 2
fi
if [ -n "$cuda" ] && ! command -v nvcc > /dev/null 2>&1; then
  printf '%s\n' \
    "build.sh: a CUDA build needs NVIDIA's CUDA toolkit (its compiler, nvcc), which is not on" \
    "the PATH. Install it (https://developer.nvidia.com/cuda-downloads; Debian and Ubuntu:" \
    "sudo apt install nvidia-cuda-toolkit), put its bin on the PATH, then run the install again." \
    >&2
  exit 2
fi

# Open MPI's Fortran compiler, where found: a run can then share cores (its mpirun's flags are Open
# MPI's: another MPI is not used).
if command -v mpif90 > /dev/null 2>&1 && mpirun --version 2> /dev/null | grep -q "Open MPI"; then
  mpi=true
  mpi_options=(--with-mpi MPIFC=mpif90)
  # configure looks for mpi.h in the folders Open MPI's Fortran compiler says, which on Debian says
  # none: its C compiler says them.
  mpi_header_folders="$(mpicc --showme:incdirs 2> /dev/null || true)"
  if [ -n "$mpi_header_folders" ]; then mpi_options+=("MPI_INC=$mpi_header_folders"); fi
  with_mpi=" and Open MPI"
  # The SCOTCH SPECFEM2D bundles to cut a run's mesh, built with the C compiler as configure has
  # it, is C older than C23, which GCC 15 and later compile by default: compiled as C17.
  plain_c_compiler="$c_compiler"
  c_compiler="$c_compiler -std=gnu17"
else
  mpi=false
  with_mpi=""
fi

work="$(mktemp -d "${TMPDIR:-/tmp}/sigpipe-specfem2d.XXXXXX")"
trap 'rm -rf "$work"' EXIT
log="$work/build.log"
step() { printf 'build.sh: %s\n' "$*"; }
failed() {
  echo "build.sh: $1 failed; the end of its output:" >&2
  tail -n 40 "$log" >&2
  exit 1
}

step "cloning SPECFEM2D $version"
git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$version" \
  https://github.com/SPECFEM/specfem2d.git "$work/specfem2d" >> "$log" 2>&1 \
  || failed "cloning SPECFEM2D $version"
found="$(git -C "$work/specfem2d" rev-parse HEAD)"
if [ "$found" != "$commit" ]; then
  echo "build.sh: SPECFEM2D's $version is at $found, not at the commit given ($commit)" >&2
  exit 1
fi
cd "$work/specfem2d"

# With attenuation, the separation of each C-PML point's coefficients from its relaxation rates
# read the rates SPECFEM2D sets at the corners alone: unset where an edge came first, as on a
# process of a run split over cores, a NaN among them stopping the run at its start. Fixed: each
# point's own, applied whatever git's whitespace settings say of its lines. A release the fix
# does not apply to is built without it.
step "fixing its C-PML under attenuation (its edges read relaxation rates never set)"
cpml_attenuation_fix=true
if ! git apply --whitespace=nowarn >> "$log" 2>&1 << 'FIX'
diff --git a/src/specfem2D/prepare_attenuation.f90 b/src/specfem2D/prepare_attenuation.f90
--- a/src/specfem2D/prepare_attenuation.f90
+++ b/src/specfem2D/prepare_attenuation.f90
@@ -571,4 +571,14 @@
           ! visco-elastic
           if (ATTENUATION_VISCOELASTIC) then
+            ! sigpipe's fix, 2026-12-20: the point's own relaxation rates, compared below in
+            ! every region (SPECFEM2D sets them at the corners only, an edge reading them unset
+            ! or a corner's)
+            if (ispec_is_elastic(ispec)) then
+              do i_sls = 1,N_SLS
+                tauinvnu(i_sls) = inv_tau_sigma_nu1(i,j,ispec,i_sls)
+                tauinvnu(i_sls+N_SLS) = inv_tau_sigma_nu2(i,j,ispec,i_sls)
+              enddo
+              call tauinvnu_arange_from_lt_to_gt(2*N_SLS,tauinvnu)
+            endif
             if (region_CPML(ispec) == CPML_XZ) then
               if (ispec_is_elastic(ispec)) then
FIX
then
  cpml_attenuation_fix=false
  step "the fix does not apply to SPECFEM2D $version: built without it, a run with C-PML" \
    "under attenuation may stop at its start."
fi

# Configured with gfortran and the C compiler (and CUDA for --cuda's generation), with the options
# given (Open MPI's, `with_mpi` saying so), then built; status 1 where a step fails, `failing`
# naming it.
configured_and_built() {
  if [ -n "$cuda" ]; then
    step "configuring it with gfortran, CUDA ($cuda)$with_mpi"
    cuda_home="$(dirname "$(dirname "$(command -v nvcc)")")"
    ./configure FC=gfortran CC="$c_compiler" --with-cuda="$cuda" CUDA_LIB="$cuda_home/lib64" \
      CUDA_INC="$cuda_home/include" "$@" >> "$log" 2>&1 || { failing="configuring"; return 1; }
  else
    step "configuring it with gfortran$with_mpi"
    ./configure FC=gfortran CC="$c_compiler" "$@" >> "$log" 2>&1 \
      || { failing="configuring"; return 1; }
  fi
  step "building xmeshfem2D and xspecfem2D on $jobs cores (some minutes)"
  make -j "$jobs" xmeshfem2D xspecfem2D >> "$log" 2>&1 || { failing="building"; return 1; }
}

failing=""
if [ "$mpi" = false ]; then
  step "Open MPI not found: a run takes one core. To share cores, install Open MPI" \
    "(sigpipe's README says how), then run the install again."
  configured_and_built || failed "$failing"
elif ! configured_and_built "${mpi_options[@]}"; then
  # SPECFEM2D not built with this Open MPI: built as where none is found, from the clone as fixed.
  echo "build.sh: $failing with Open MPI failed; the end of its output:" >&2
  tail -n 40 "$log" >&2
  step "building it again without Open MPI: a run takes one core."
  git clean -fdxq >> "$log" 2>&1 || failed "cleaning the clone"
  mpi=false with_mpi="" c_compiler="$plain_c_compiler"
  configured_and_built || failed "$failing"
fi

step "installing them into $prefix"
mkdir -p "$prefix/bin"
cp bin/xmeshfem2D bin/xspecfem2D "$prefix/bin/"
if [ -n "$cuda" ]; then built_for_cuda=true; else built_for_cuda=false; fi
printf '{"version": "%s", "commit": "%s", "cuda": %s, "mpi": %s, "cpml_attenuation_fix": %s}\n' \
  "$version" "$commit" "$built_for_cuda" "$mpi" "$cpml_attenuation_fix" \
  > "$prefix/sigpipe-specfem2d.json"
step "SPECFEM2D $version is installed in $prefix"
