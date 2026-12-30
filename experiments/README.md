# Experimental fixtures

The three supplied OpenQASM 2.0 files prepare Ry(pi/3)|0> and measure Pauli X, Y, Z respectively (H; Sdg then H; direct Z). The ideal expectation vector is (sqrt(3)/2, 0, 1/2); these are analytic predictions, not measured counts. The idle JSON and Qblox schedule-generation script are unmodified separate fixtures. QASM parsing/simulation and Qblox execution were NOT RUN in the current environment; a compatible SDK and hardware calibration are required. No device jobs were submitted. The reset-X-measure schedule is not a compiled implementation of the three QASM files.
