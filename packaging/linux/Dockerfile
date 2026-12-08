FROM ubuntu:22.04 AS dawn-onnxruntime
ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /build
COPY dewarper-dawn-onnxruntime .
RUN apt-get update && apt-get build-dep -y --no-install-recommends ./*~jammy1.dsc && \
    dpkg-source --extract *~jammy1.dsc source && cd source && \
    dpkg-buildpackage --build=binary --no-sign
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
COPY --from=dawn-onnxruntime /build/*.deb /packages/
COPY dewarper/*~jammy1.dsc /packages/
RUN apt-get update && apt-get install -y --no-install-recommends /packages/*.deb \
      ca-certificates ninja-build python3-numpy python3-opencv python3-pil xauth xvfb && \
    apt-get build-dep -y --no-install-recommends /packages/*.dsc && \
    rm -rf /var/lib/apt/lists/*
