#!/bin/bash
set -e  # stop on any error

# Rebuild core library only if missing
[ -f ../../build/lib/libolbcore.a ] || make -C ../.. core

# Recompile only if a local header changed since last build.
# (Makefile tracks .cpp→.o but not .h→.o)
if [ -f fish_swimmer_6dof.o ]; then
  if find . -maxdepth 1 -name '*.h' -newer fish_swimmer_6dof.o | grep -q .; then
    echo "[run.sh] Local header changed — forcing recompile"
    touch fish_swimmer_6dof.cpp
  fi
else
  touch fish_swimmer_6dof.cpp
fi
make -j$(sysctl -n hw.ncpu 2>/dev/null || nproc)

# Run
mpirun -np 6 --bind-to none --stdin 0 ./fish_swimmer_6dof

# Plot results
python postprocess.py
