make clean
make
mpirun -np 6 --bind-to none --stdin 0 ./fish_swimmer_6dof
