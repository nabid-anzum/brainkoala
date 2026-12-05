#!/bin/sh
set -eu

export DEBIAN_FRONTEND=noninteractive

apt-get update

apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    ca-certificates

apt-get clean
rm -rf /var/lib/apt/lists/*
