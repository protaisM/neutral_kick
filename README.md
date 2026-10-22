# Neutral KICK (Kinetic Inelastic Collision Kernel)

KICK is a module for kinetic plasma-neutral interactions.
It produces gyrokinetic source and sink term for ionization,
charge exchange and recombination, for arbitrary ion, electron
and neutral distribution functions.

## Getting Started

### Installing

* Clone this github repo
* Create build directory and compile the project
```
mkdir build && cd build
cmake -S .. -B .
make
```

### Executing program

The executables will be in the bin directory.
```
# ionization
./compute_G_N # for the precomputations
./compute_gyro_iz # for the source terms
# OR
./scan_gyro_iz # to do a scan
# charge exchange
./compute_gyro_CX # for charge exchange
```
For the post-process
```
cd post-process
export PYTHONPATH=$PYTHONPATH:$PWD
```

## Authors

Matthieu Protais

