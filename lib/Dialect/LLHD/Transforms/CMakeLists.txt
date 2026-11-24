add_circt_dialect_library(CIRCTLLHDTransforms
  CaptureUtils.cpp
  CombineDrives.cpp
  Deseq.cpp
  DeseqUtils.cpp
  HoistNets.cpp
  HoistSignals.cpp
  InlineCalls.cpp
  LowerProcesses.cpp
  Mem2Reg.cpp
  ObservationUtils.cpp
  ProjectionUtils.cpp
  RemoveControlFlow.cpp
  Sig2Reg.cpp
  UnrollLoops.cpp
  WrapProceduralOps.cpp

  DEPENDS
  CIRCTLLHDTransformsIncGen

  LINK_LIBS PUBLIC
  CIRCTComb
  CIRCTHW
  CIRCTLLHD
  CIRCTSeq
  CIRCTSim
  MLIRAnalysis
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRIR
  MLIRSCFDialect
  MLIRTransformUtils
  MLIRUBDialect
)
