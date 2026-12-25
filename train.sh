#!/bin/sh
set -eu
clang -std=c11 -Wall -Wextra -O2 main.c -o main -lm
