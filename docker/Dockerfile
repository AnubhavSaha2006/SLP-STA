# Environment of the SLP-STA sizer: the MLCAD'25 contest build of OpenROAD (pinned), Python 3.10 with
# numpy 1.24.4 / scipy 1.8.0 / highspy 1.7.2 (the versions all reported results were produced with).
# Build (about 1 hour, image ~13 GB):   docker build -t slp-sta-sizer -f docker/Dockerfile docker
FROM ubuntu:22.04
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates curl unzip sudo build-essential gcc-11 g++-11 \
        python3 python3-dev python3-pip python3-scipy libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# MLCAD'25 contest scripts + OpenROAD (the exact commits used for the results)
ARG MLCAD_COMMIT=e70f4700e229f68da3e98ec6c86d5129edb0ca0b
WORKDIR /app
RUN git clone https://github.com/ASU-VDA-Lab/MLCAD25-Contest-Scripts-Benchmarks.git \
    && cd MLCAD25-Contest-Scripts-Benchmarks && git checkout $MLCAD_COMMIT \
    && git submodule update --init --recursive OpenROAD
WORKDIR /app/MLCAD25-Contest-Scripts-Benchmarks/OpenROAD
RUN ./etc/DependencyInstaller.sh -all
RUN mkdir -p build && cd build && cmake .. && make -j"$(nproc)"

RUN pip3 install --no-cache-dir numpy==1.24.4 highspy==1.7.2
ENV LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1
ENV OPENROAD=/app/MLCAD25-Contest-Scripts-Benchmarks/OpenROAD/build/src/openroad
ENV OPENROAD_SRC=/app/MLCAD25-Contest-Scripts-Benchmarks/OpenROAD
WORKDIR /work
