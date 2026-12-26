#!/bin/bash

set -e

cd /afs/cern.ch/user/u/urahaman/Quantum-neutrino-Amol-Basu/Quantum_F-l_MFT/single_angle/entanglement

python3 -u entanglement_general_Ne_Nx1_t10-amp-max.py "$1"
