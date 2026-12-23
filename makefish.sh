#!/bin/bash
# makefish.sh

# install packages if not already installed
unzip -v &> /dev/null || pacman -S --noconfirm unzip
make -v &> /dev/null || pacman -S --noconfirm make
g++ -v &> /dev/null || pacman -S --noconfirm "${MINGW_PACKAGE_PREFIX}-gcc"
pacman -Q "${MINGW_PACKAGE_PREFIX}-openblas" &> /dev/null || pacman -S --noconfirm "${MINGW_PACKAGE_PREFIX}-openblas"

cd src

# build Stockfish executable
make build ARCH=x86-64-avx2 blas=yes
strip stockfish.exe
mv stockfish.exe ../stockfish-x86-64-avx2-windows-2026-12-23.exe
make clean
cd
