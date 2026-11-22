FROM ubuntu:24.04
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake ninja-build python3 python3-numpy git curl xz-utils build-essential libusb-1.0-0-dev pkg-config >/dev/null
RUN curl -fsSL https://developer.arm.com/-/media/Files/downloads/gnu/15.2.rel1/binrel/arm-gnu-toolchain-15.2.rel1-aarch64-arm-none-eabi.tar.xz | tar -xJ -C /opt && ln -s /opt/arm-gnu-toolchain-15.2.rel1-aarch64-arm-none-eabi /opt/arm
ENV PATH=/opt/arm/bin:$PATH
RUN git clone -q --depth 1 --branch 2.3.1 --recurse-submodules --shallow-submodules https://github.com/raspberrypi/pico-sdk /opt/pico-sdk
ENV PICO_SDK_PATH=/opt/pico-sdk
