# SPECFEM2D for sigpipe's runs, in an image built by its build.sh: `python -m sigpipe.specfem2d
# install --docker` builds it, giving SPECFEM2D's release and commit (programs.py's), for the CPU
# on Debian, or with --cuda for NVIDIA's GPUs on NVIDIA's CUDA images (BUILD_BASE, RUN_BASE) for
# its GPU's generation (SPECFEM2D_CUDA); with Open MPI, a run sharing the cores it is given, and
# sigpipe's fix to SPECFEM2D's C-PML under attenuation (build.sh's): an image without either is
# not built. Its programs are on its PATH; a run's folder is mounted at /run.
ARG BUILD_BASE=debian:stable-slim
ARG RUN_BASE=debian:stable-slim

FROM ${BUILD_BASE} AS build
ARG SPECFEM2D_VERSION
ARG SPECFEM2D_COMMIT
ARG SPECFEM2D_CUDA=
RUN apt-get update \
    && apt-get install --yes --no-install-recommends ca-certificates g++ gcc gfortran git make \
       libopenmpi-dev openmpi-bin \
    && rm -rf /var/lib/apt/lists/*
COPY build.sh /build.sh
RUN bash /build.sh --prefix /opt/specfem2d --version "${SPECFEM2D_VERSION}" \
    --commit "${SPECFEM2D_COMMIT}" --jobs "$(nproc)" ${SPECFEM2D_CUDA:+--cuda "${SPECFEM2D_CUDA}"} \
    && { grep -q '"mpi": true' /opt/specfem2d/sigpipe-specfem2d.json \
        || { echo "SPECFEM2D was built without Open MPI: its build with it failed (above)." >&2; \
            exit 1; }; } \
    && { grep -q '"cpml_attenuation_fix": true' /opt/specfem2d/sigpipe-specfem2d.json \
        || { echo "SPECFEM2D was built without sigpipe's fix: it did not apply (above)." >&2; \
            exit 1; }; }

FROM ${RUN_BASE}
ARG SPECFEM2D_VERSION
ARG SPECFEM2D_COMMIT
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgfortran5 openmpi-bin \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/specfem2d /opt/specfem2d
ENV PATH=/opt/specfem2d/bin:${PATH} OMP_NUM_THREADS=1
LABEL sigpipe.specfem2d.version="${SPECFEM2D_VERSION}" \
    sigpipe.specfem2d.commit="${SPECFEM2D_COMMIT}" \
    sigpipe.specfem2d.mpi="true" \
    sigpipe.specfem2d.cpml_attenuation_fix="true"
