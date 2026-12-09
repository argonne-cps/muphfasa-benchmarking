# GNUmakefile for shear2d benchmark (benchmarks/shear2d/).
# Uses Make.muphfasa from external/muphfasa, with local InitData.cpp
# (shear wave) overriding the default quiescent start via VPATH.

TOP := ../../external/muphfasa

DIM ?= 2

EBASE = bench

CEXE_headers += ../bench.H
CEXE_sources += ../bench.cpp
CEXE_sources += main.cpp
# Local InitData.cpp and ShearWaveAnalytic.H provide shear-wave IC (VPATH precedence)
CEXE_sources += InitData.cpp
VPATH_LOCATIONS += ..
INCLUDE_LOCATIONS += ..

include $(TOP)/Make.muphfasa

# Ensure local ShearWaveAnalytic.H is found
INCLUDE_LOCATIONS += .
