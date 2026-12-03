// RUN: circt-opt %s --lower-arc-to-llvm | FileCheck %s

// CHECK-LABEL: llvm.func @Types(
// CHECK-SAME:    %arg0: !llvm.ptr
// CHECK-SAME:    %arg1: !llvm.ptr
// CHECK-SAME:    %arg2: !llvm.ptr
// CHECK-SAME:    %arg3: i64
// CHECK-SAME:  ) -> !llvm.struct<(
// CHECK-SAME:    ptr
// CHECK-SAME:    ptr
// CHECK-SAME:    ptr
// CHECK-SAME:    i64
// CHECK-SAME:  )> {
func.func @Types(
  %arg0: !arc.storage,
  %arg1: !arc.state<i1>,
  %arg2: !arc.memory<4 x i7, i2>,
  %arg3: !llhd.time
) -> (
  !arc.storage,
  !arc.state<i1>,
  !arc.memory<4 x i7, i2>,
  !llhd.time
) {
  return %arg0, %arg1, %arg2, %arg3 : !arc.storage, !arc.state<i1>, !arc.memory<4 x i7, i2>, !llhd.time
  // CHECK: llvm.return
  // CHECK-SAME: !llvm.struct<(ptr, ptr, ptr, i64)>
}
// CHECK-NEXT: }

// CHECK-LABEL: llvm.func @StorageTypes(
// CHECK-SAME:    %arg0: !llvm.ptr
// CHECK-SAME:  ) -> !llvm.struct<(
// CHECK-SAME:    ptr
// CHECK-SAME:    ptr
// CHECK-SAME:    ptr
// CHECK-SAME:  )> {
func.func @StorageTypes(%arg0: !arc.storage) -> (!arc.state<i1>, !arc.memory<4 x i1, i2>, !arc.storage) {
  %0 = arc.storage.get %arg0[42] : !arc.storage -> !arc.state<i1>
  // CHECK-NEXT: [[OFFSET:%.+]] = llvm.mlir.constant(42 :
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[[[OFFSET]]]
  %1 = arc.storage.get %arg0[43] : !arc.storage -> !arc.memory<4 x i1, i2>
  // CHECK-NEXT: [[OFFSET:%.+]] = llvm.mlir.constant(43 :
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[[[OFFSET]]]
  %2 = arc.storage.get %arg0[44] : !arc.storage -> !arc.storage
  // CHECK-NEXT: [[OFFSET:%.+]] = llvm.mlir.constant(44 :
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[[[OFFSET]]]
  return %0, %1, %2 : !arc.state<i1>, !arc.memory<4 x i1, i2>, !arc.storage
  // CHECK: llvm.return
}
// CHECK-NEXT: }

// CHECK-LABEL: llvm.func @StateAllocation(
// CHECK-SAME:    %arg0: !llvm.ptr) {
func.func @StateAllocation(%arg0: !arc.storage) {
  arc.root_input "a", %arg0 {offset = 0} : (!arc.storage) -> !arc.state<i1>
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[0]
  arc.root_output "b", %arg0 {offset = 1} : (!arc.storage) -> !arc.state<i2>
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[1]
  arc.alloc_state %arg0 {offset = 2} : (!arc.storage) -> !arc.state<i3>
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[2]
  arc.alloc_memory %arg0 {offset = 3, stride = 1} : (!arc.storage) -> !arc.memory<4 x i1, i2>
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[3]
  arc.alloc_storage %arg0[7], 3
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[7]
  return
  // CHECK-NEXT: llvm.return
}
// CHECK-NEXT: }

// CHECK-LABEL: llvm.func @StateUpdates(
// CHECK-SAME:    %arg0: !llvm.ptr) {
func.func @StateUpdates(%arg0: !arc.storage) {
  %0 = arc.alloc_state %arg0 {offset = 0} : (!arc.storage) -> !arc.state<i1>
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[0]
  %1 = arc.state_read %0 : <i1>
  // CHECK-NEXT: [[LOAD:%.+]] = llvm.load [[PTR]] : !llvm.ptr -> i1
  arc.state_write %0 = %1 : <i1>
  // CHECK-NEXT: llvm.store [[LOAD]], [[PTR]] : i1, !llvm.ptr
  return
  // CHECK-NEXT: llvm.return
}
// CHECK-NEXT: }

// CHECK-LABEL: llvm.func @MemoryUpdates(
// CHECK-SAME:    %arg0: !llvm.ptr, %arg1: i1) {
func.func @MemoryUpdates(%arg0: !arc.storage, %enable: i1) {
  %0 = arc.alloc_memory %arg0 {offset = 0, stride = 6} : (!arc.storage) -> !arc.memory<4 x i42, i19>
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[0]

  %clk = hw.constant true
  %c3_i19 = hw.constant 3 : i19
  // CHECK-NEXT: llvm.mlir.constant(true
  // CHECK-NEXT: [[THREE:%.+]] = llvm.mlir.constant(3

  %1 = arc.memory_read %0[%c3_i19] : <4 x i42, i19>
  %2 = arith.addi %1, %1 : i42
  // CHECK-NEXT:   [[ADDR:%.+]] = llvm.zext [[THREE]] : i19 to i20
  // CHECK-NEXT:   [[FOUR:%.+]] = llvm.mlir.constant(4
  // CHECK-NEXT:   [[INBOUNDS:%.+]] = llvm.icmp "ult" [[ADDR]], [[FOUR]]
  // CHECK-NEXT:   [[GEP:%.+]] = llvm.getelementptr [[PTR]][[[ADDR]]] : (!llvm.ptr, i20) -> !llvm.ptr, i64
  // CHECK-NEXT:   [[SAFE:%.+]] = llvm.select [[INBOUNDS]], [[GEP]], [[PTR]] : i1, !llvm.ptr
  // CHECK-NEXT:   [[TMP:%.+]] = llvm.load [[SAFE]] : !llvm.ptr -> i42
  // CHECK-NEXT:   [[ZERO:%.+]] = llvm.mlir.zero : i42
  // CHECK-NEXT:   [[LOADED:%.+]] = llvm.select [[INBOUNDS]], [[TMP]], [[ZERO]] : i1, i42
  // CHECK-NEXT:   [[ADDED:%.+]] = llvm.add [[LOADED]], [[LOADED]]

  arc.memory_write %0[%c3_i19], %2 : <4 x i42, i19>
  // CHECK-NEXT:   [[ADDR:%.+]] = llvm.zext [[THREE]] : i19 to i20
  // CHECK-NEXT:   [[FOUR:%.+]] = llvm.mlir.constant(4
  // CHECK-NEXT:   [[INBOUNDS:%.+]] = llvm.icmp "ult" [[ADDR]], [[FOUR]]
  // CHECK-NEXT:   [[GEP:%.+]] = llvm.getelementptr [[PTR]][[[ADDR]]] : (!llvm.ptr, i20) -> !llvm.ptr, i64
  // CHECK-NEXT:   [[SAFE:%.+]] = llvm.select [[INBOUNDS]], [[GEP]], [[PTR]] : i1, !llvm.ptr
  // CHECK-NEXT:   [[OLD:%.+]] = llvm.load [[SAFE]] : !llvm.ptr -> i42
  // CHECK-NEXT:   [[NEW:%.+]] = llvm.select [[INBOUNDS]], [[ADDED]], [[OLD]] : i1, i42
  // CHECK-NEXT:   llvm.store [[NEW]], [[SAFE]] : i42, !llvm.ptr
  return
  // CHECK-NEXT:   llvm.return
}
// CHECK-NEXT: }

// CHECK-LABEL: llvm.func @zeroCount(
func.func @zeroCount(%arg0 : i32) {
  // CHECK-NEXT: "llvm.intr.ctlz"(%arg0) <{is_zero_poison = true}> : (i32) -> i32
  %0 = arc.zero_count leading %arg0  : i32
  // CHECK-NEXT: "llvm.intr.cttz"(%arg0) <{is_zero_poison = true}> : (i32) -> i32
  %1 = arc.zero_count trailing %arg0  : i32
  return
}

// FIXME: this does not really belong here, but there is no better place either.
// CHECK-LABEL: llvm.func @lowerCombParity(
func.func @lowerCombParity(%arg0: i32) -> i1 {
  // CHECK: %[[CNT:.*]] = llvm.intr.ctpop(%arg0) : (i32) -> i32
  // CHECK: llvm.trunc %[[CNT]] : i32 to i1
  %0 = comb.parity %arg0 : i32

  return %0 : i1
}

// CHECK-LABEL: llvm.func @funcCallOp(
func.func @funcCallOp(%arg0: i32) -> (i32, i32) {
  // CHECK-NEXT: [[V0:%.+]] = llvm.call @dummyFuncCallee(%arg0) : (i32) -> !llvm.struct<(i32, i32)>
  // CHECK-NEXT: [[V1:%.+]] = llvm.extractvalue [[V0]][0] : !llvm.struct<(i32, i32)>
  // CHECK-NEXT: [[V2:%.+]] = llvm.extractvalue [[V0]][1] : !llvm.struct<(i32, i32)>
  %0:2 = func.call @dummyFuncCallee(%arg0) : (i32) -> (i32, i32)
  // CHECK-NEXT: [[V3:%.+]] = llvm.mlir.poison : !llvm.struct<(i32, i32)>
  // CHECK-NEXT: [[V4:%.+]] = llvm.insertvalue [[V1]], [[V3]][0] : !llvm.struct<(i32, i32)>
  // CHECK-NEXT: [[V5:%.+]] = llvm.insertvalue [[V2]], [[V4]][1] : !llvm.struct<(i32, i32)>
  // CHECK-NEXT: llvm.return [[V5]] :
  func.return %0#0, %0#1 : i32, i32
}
func.func @dummyFuncCallee(%arg0: i32) -> (i32, i32) {
  func.return %arg0, %arg0 : i32, i32
}

func.func @seqClocks(%clk1: !seq.clock, %clk2: !seq.clock) -> !seq.clock {
  %0 = seq.from_clock %clk1
  %1 = seq.from_clock %clk2
  %2 = arith.xori %0, %1 : i1
  %3 = seq.to_clock %2
  %4 = seq.clock_inv %3
  %5 = seq.clock_gate %4, %0
  return %5 : !seq.clock
}
// CHECK-LABEL: llvm.func @seqClocks
//  CHECK-SAME: ([[CLK1:%.+]]: i1, [[CLK2:%.+]]: i1)
//       CHECK: [[RES:%.+]] = llvm.xor [[CLK1]], [[CLK2]]
//       CHECK: [[TRUE:%.+]] = llvm.mlir.constant(true) : i1
//       CHECK: [[RES1:%.+]] = llvm.xor [[RES]], [[TRUE]] : i1
//       CHECK: [[RES2:%.+]] = llvm.and [[RES1]], [[CLK1]] : i1
//       CHECK: llvm.return [[RES2]] : i1

// CHECK-LABEL: llvm.func @ReadAggregates(
// CHECK-SAME: %arg0: !llvm.ptr
// CHECK-SAME: %arg1: !llvm.ptr
func.func @ReadAggregates(%arg0: !arc.state<!hw.struct<a: i1, b: i1>>, %arg1: !arc.state<!hw.array<4xi1>>) {
  // CHECK: llvm.load %arg0 : !llvm.ptr -> !llvm.struct<(i1, i1)>
  // CHECK: llvm.load %arg1 : !llvm.ptr -> !llvm.array<4 x i1>
  arc.state_read %arg0 : <!hw.struct<a: i1, b: i1>>
  arc.state_read %arg1 : <!hw.array<4xi1>>
  return
}

// CHECK-LABEL: llvm.func @WriteStruct(
// CHECK-SAME: %arg0: !llvm.ptr
// CHECK-SAME: %arg1: !llvm.struct<(i1, i1)>
func.func @WriteStruct(%arg0: !arc.state<!hw.struct<a: i1, b: i1>>, %arg1: !hw.struct<a: i1, b: i1>) {
  // CHECK: [[CONST:%.+]] = llvm.load {{%.+}} : !llvm.ptr -> !llvm.struct<(i1, i1)>
  %0 = hw.aggregate_constant [false, false] : !hw.struct<a: i1, b: i1>
  // CHECK: llvm.store [[CONST]], %arg0 : !llvm.struct<(i1, i1)>, !llvm.ptr
  // CHECK: llvm.store %arg1, %arg0 : !llvm.struct<(i1, i1)>, !llvm.ptr
  arc.state_write %arg0 = %0 : <!hw.struct<a: i1, b: i1>>
  arc.state_write %arg0 = %arg1 : <!hw.struct<a: i1, b: i1>>
  return
}

// CHECK-LABEL: llvm.func @WriteArray(
// CHECK-SAME: %arg0: !llvm.ptr
// CHECK-SAME: %arg1: !llvm.array<4 x i1>
func.func @WriteArray(%arg0: !arc.state<!hw.array<4xi1>>, %arg1: !hw.array<4xi1>) {
  // CHECK: [[CONST:%.+]] = llvm.load {{%.+}} : !llvm.ptr -> !llvm.array<4 x i1>
  %0 = hw.aggregate_constant [false, false, false, false] : !hw.array<4xi1>
  // CHECK: llvm.store [[CONST]], %arg0 : !llvm.array<4 x i1>, !llvm.ptr
  // CHECK: llvm.store %arg1, %arg0 : !llvm.array<4 x i1>, !llvm.ptr
  arc.state_write %arg0 = %0 : <!hw.array<4xi1>>
  arc.state_write %arg0 = %arg1 : <!hw.array<4xi1>>
  return
}

// The branches through an empty body are folded away.
// CHECK-LABEL: llvm.func @ExecuteEmpty
func.func @ExecuteEmpty() {
  arc.execute {
    arc.output
  }
  // CHECK-NEXT: llvm.return
  return
}

// CHECK-LABEL: llvm.func @ExecuteWithOperandsAndResults
func.func @ExecuteWithOperandsAndResults(%arg0: i42, %arg1: !hw.array<4xi19>, %arg2: !arc.storage) {
  // CHECK-NEXT: llvm.br [[BB:\^.+]](%arg0, %arg1, %arg2 : i42, !llvm.array<4 x i19>, !llvm.ptr)
  // CHECK-NEXT: [[BB]]([[ARG0:%.+]]: i42, [[ARG1:%.+]]: !llvm.array<4 x i19>, [[ARG2:%.+]]: !llvm.ptr):
  %4:3 = arc.execute (%arg0, %arg1, %arg2 : i42, !hw.array<4xi19>, !arc.storage) -> (i42, !hw.array<4xi19>, !arc.storage) {
  ^bb0(%0: i42, %1: !hw.array<4xi19>, %2: !arc.storage):
    // CHECK-NEXT: llvm.br [[BB:\^.+]]([[ARG2]] : !llvm.ptr)
    cf.br ^bb1(%2 : !arc.storage)
  ^bb1(%3: !arc.storage):
    // CHECK-NEXT: [[BB]]([[ARG2:%.+]]: !llvm.ptr):
    // CHECK-NEXT: llvm.br [[BB:\^.+]]([[ARG0]], [[ARG1]], [[ARG2]] : i42, !llvm.array<4 x i19>, !llvm.ptr)
    arc.output %0, %1, %3 : i42, !hw.array<4xi19>, !arc.storage
  }
  // CHECK-NEXT: [[BB]]([[ARG0:%.+]]: i42, [[ARG1:%.+]]: !llvm.array<4 x i19>, [[ARG2:%.+]]: !llvm.ptr):
  // CHECK-NEXT: llvm.call @Dummy([[ARG0:%.+]], [[ARG1:%.+]], [[ARG2:%.+]]) : (i42, !llvm.array<4 x i19>, !llvm.ptr) -> ()
  call @Dummy(%4#0, %4#1, %4#2) : (i42, !hw.array<4xi19>, !arc.storage) -> ()
  // CHECK-NEXT: llvm.return
  return
}

// CHECK-LABEL: @issue9171
func.func @issue9171(%arg0: !arc.state<!hw.array<4xi1>>, %idx: i2) -> (i1) {

  // Load the array from memory
  // CHECK-NEXT: [[ARRLD:%.+]]  = llvm.load %arg0 : !llvm.ptr -> !llvm.array<4 x i1>
  // CHECK-NEXT: [[CCLTH:%.+]]  = builtin.unrealized_conversion_cast [[ARRLD]]
  // CHECK-NEXT: [[CCHTL:%.+]]  = builtin.unrealized_conversion_cast [[CCLTH]]

  // Spill the array value on the stack
  // CHECK-NEXT: [[CST1:%.+]]   = llvm.mlir.constant(1 : i32) : i32
  // CHECK-NEXT: [[ALLOCA:%.+]] = llvm.alloca [[CST1]] x !llvm.array<4 x i1>
  // CHECK-NEXT: llvm.store [[CCHTL]], [[ALLOCA]] : !llvm.array<4 x i1>, !llvm.ptr

  // Write the new value to memory
  // CHECK:      [[CPTR:%.+]]   = llvm.mlir.addressof
  // CHECK-NEXT: [[CARR:%.+]]   = llvm.load [[CPTR]] : !llvm.ptr -> !llvm.array<4 x i1>
  // CHECK-NEXT: llvm.store [[CARR]], %arg0 : !llvm.array<4 x i1>, !llvm.ptr

  // Load saved value from the stack
  // CHECK-NEXT: [[IDX:%.+]]    = llvm.zext %arg1 : i2 to i3
  // CHECK-NEXT: [[GPTR:%.+]]   = llvm.getelementptr [[ALLOCA]][0, [[IDX]]]
  // CHECK-NEXT: [[LD:%.+]]     = llvm.load [[GPTR]]
  // CHECK-NEXT: llvm.return [[LD]] : i1

  %pre = arc.state_read %arg0 : <!hw.array<4xi1>>
  %cst = hw.aggregate_constant [false, true, true, false] : !hw.array<4xi1>
  arc.state_write %arg0 = %cst : <!hw.array<4xi1>>
  %get = hw.array_get %pre[%idx] : !hw.array<4xi1>, i2
  return %get : i1
}

// CHECK-LABEL: llvm.mlir.global
// CHECK-SAME:  internal constant @[[NAMESYM:.+]]("fooModelName\00")
// CHECK:  llvm.mlir.global external @arcRuntimeModel_fooModelSym() {addr_space = 0 : i32} : !llvm.struct<(i64, i64, ptr, ptr)> {
// CHECK:    %0 = llvm.mlir.constant({{.+}} : i64) : i64
// CHECK:    %1 = llvm.mlir.constant(1234567 : i64) : i64
// CHECK:    %2 = llvm.mlir.addressof @[[NAMESYM]] : !llvm.ptr
// CHECK:    %3 = llvm.mlir.zero : !llvm.ptr
// CHECK:    %4 = llvm.mlir.poison : !llvm.struct<(i64, i64, ptr, ptr)>
// CHECK:    %5 = llvm.insertvalue %0, %4[0] : !llvm.struct<(i64, i64, ptr, ptr)>
// CHECK:    %6 = llvm.insertvalue %1, %5[1] : !llvm.struct<(i64, i64, ptr, ptr)>
// CHECK:    %7 = llvm.insertvalue %2, %6[2] : !llvm.struct<(i64, i64, ptr, ptr)>
// CHECK:    %8 = llvm.insertvalue %3, %7[3] : !llvm.struct<(i64, i64, ptr, ptr)>
// CHECK:  }

arc.runtime.model @arcRuntimeModel_fooModelSym "fooModelName" numStateBytes 1234567

func.func private @Dummy(%arg0: i42, %arg1: !hw.array<4xi19>, %arg2: !arc.storage)


// CHECK-LABEL: llvm.func @Time
// CHECK-SAME: (%arg0: !llvm.ptr)
// CHECK-SAME: -> !llvm.struct<(i64, i64, i64)>
func.func @Time(%arg0: !arc.storage) -> (i64, !llhd.time, i64) {
  // The context is the same pointer as the storage, so it folds away.
  // CHECK-NEXT: [[TIME:%.+]] = llvm.load %arg0 : !llvm.ptr -> i64
  // CHECK-NOT: int_to_time
  // CHECK-NOT: time_to_int
  %ctx = arc.as_context %arg0 : !arc.storage
  %0 = arc.current_time %ctx
  %1 = llhd.int_to_time %0
  %2 = llhd.time_to_int %1
  // CHECK-NEXT: [[TMP1:%.+]] = llvm.mlir.poison : !llvm.struct<(i64, i64, i64)>
  // CHECK-NEXT: [[TMP2:%.+]] = llvm.insertvalue [[TIME]], [[TMP1]][0]
  // CHECK-NEXT: [[TMP3:%.+]] = llvm.insertvalue [[TIME]], [[TMP2]][1]
  // CHECK-NEXT: [[TMP4:%.+]] = llvm.insertvalue [[TIME]], [[TMP3]][2]
  // CHECK-NEXT: llvm.return [[TMP4]]
  return %0, %1, %2 : i64, !llhd.time, i64
}


// CHECK-LABEL: llvm.func @ConstantTime
// CHECK-SAME: -> !llvm.struct<(i64, i64, i64)>
func.func @ConstantTime() -> (!llhd.time, !llhd.time, !llhd.time) {
  // CHECK-DAG: llvm.mlir.constant(42 : i64) : i64
  // CHECK-DAG: llvm.mlir.constant(7000 : i64) : i64
  // CHECK-DAG: llvm.mlir.constant(10000000 : i64) : i64
  %0 = llhd.constant_time <42fs, 0d>
  %1 = llhd.constant_time <7ps, 0d>
  %2 = llhd.constant_time <10ns, 0d>
  return %0, %1, %2 : !llhd.time, !llhd.time, !llhd.time
}


// CHECK-LABEL: llvm.func @NextWakeup
// CHECK-SAME: (%[[STATE:.*]]: !llvm.ptr, %[[T:.*]]: i64)
func.func @NextWakeup(%state: !arc.storage, %t: i64) -> i64 {
  %ctx = arc.as_context %state : !arc.storage
  // CHECK-NEXT: %[[WGEP:.*]] = llvm.getelementptr %[[STATE]][16] : (!llvm.ptr) -> !llvm.ptr, i8
  // CHECK-NEXT: llvm.store %[[T]], %[[WGEP]] : i64, !llvm.ptr
  arc.set_next_wakeup %ctx, %t
  // CHECK-NEXT: %[[RGEP:.*]] = llvm.getelementptr %[[STATE]][16] : (!llvm.ptr) -> !llvm.ptr, i8
  // CHECK-NEXT: %[[OUT:.*]] = llvm.load %[[RGEP]] : !llvm.ptr -> i64
  %0 = arc.get_next_wakeup %ctx
  // CHECK-NEXT: llvm.return %[[OUT]]
  return %0 : i64
}

// CHECK-LABEL: llvm.func @DumpOps
// CHECK-SAME: (%[[STATE:.*]]: !llvm.ptr)
func.func @DumpOps(%state: !arc.storage) {
  %ctx = arc.as_context %state : !arc.storage
  // CHECK-NEXT: %[[NAME:.*]] = llvm.mlir.addressof @{{.*}} : !llvm.ptr
  // CHECK-NEXT: llvm.call @arcRuntimeIR_dumpFile(%[[STATE]], %[[NAME]]) : (!llvm.ptr, !llvm.ptr) -> ()
  arc.dump_file %ctx, "waves.vcd"
  // CHECK-NEXT: llvm.call @arcRuntimeIR_dumpVars(%[[STATE]]) : (!llvm.ptr) -> ()
  arc.dump_vars %ctx
  return
}

// CHECK-LABEL: llvm.func @PlusArgs
func.func @PlusArgs() -> (i1, i1, i42) {
  // CHECK: %[[PREFIX:.*]] = llvm.mlir.addressof @{{.*}} : !llvm.ptr
  // CHECK: %[[TEST:.*]] = llvm.call @arcRuntimeIR_testPlusArgs(%[[PREFIX]]) : (!llvm.ptr) -> i8
  // CHECK: %[[FOUND1:.*]] = llvm.icmp "ne" %[[TEST]], %{{.*}} : i8
  %0 = sim.plusargs.test "foo"
  // CHECK: %[[FMT:.*]] = llvm.mlir.addressof @{{.*}} : !llvm.ptr
  // CHECK: %[[SLOT:.*]] = llvm.alloca %{{.*}} x i64 : (i32) -> !llvm.ptr
  // CHECK: llvm.store %{{.*}}, %[[SLOT]] : i64, !llvm.ptr
  // CHECK: %[[BITS:.*]] = llvm.mlir.constant(42 : i32) : i32
  // CHECK: %[[VAL:.*]] = llvm.call @arcRuntimeIR_valuePlusArgs(%[[FMT]], %[[SLOT]], %[[BITS]]) : (!llvm.ptr, !llvm.ptr, i32) -> i8
  // CHECK: %[[FOUND2:.*]] = llvm.icmp "ne" %[[VAL]], %{{.*}} : i8
  // CHECK: %[[WORDS:.*]] = llvm.load %[[SLOT]] : !llvm.ptr -> i64
  // CHECK: %[[RESULT:.*]] = llvm.trunc %[[WORDS]] : i64 to i42
  %1, %2 = sim.plusargs.value "bar=%d" : i42
  return %0, %1, %2 : i1, i1, i42
}

// CHECK-LABEL: llvm.func @ReadMem
// CHECK-SAME: (%[[MEM:.*]]: !llvm.array<4 x i8>)
func.func @ReadMem(%mem: !hw.array<4xi8>) -> !hw.array<4xi8> {
  // CHECK: %[[NAME:.*]] = llvm.mlir.addressof @{{.*}} : !llvm.ptr
  // CHECK: %[[SLOT:.*]] = llvm.alloca %{{.*}} x !llvm.array<4 x i8> : (i32) -> !llvm.ptr
  // CHECK: llvm.store %[[MEM]], %[[SLOT]] : !llvm.array<4 x i8>, !llvm.ptr
  // CHECK: llvm.call @arcRuntimeIR_readMem(%[[NAME]], %[[SLOT]], {{.*}}) : (!llvm.ptr, !llvm.ptr, i64, i32, i32, i8, i8, i64, i64, i64) -> ()
  // CHECK: %[[RESULT:.*]] = llvm.load %[[SLOT]] : !llvm.ptr -> !llvm.array<4 x i8>
  // CHECK: llvm.return %[[RESULT]]
  %name = sim.string.literal "mem.hex"
  %0 = sim.sv.readmem %name, %mem {dimDescending = array<i1: false>, dimLows = array<i64: 0>} : !hw.array<4xi8>
  return %0 : !hw.array<4xi8>
}

// CHECK-LABEL: llvm.func @AssocArrays
// CHECK-SAME: (%[[KEY:.*]]: i32, %[[VALUE:.*]]: i8)
func.func @AssocArrays(%key: i32, %value: i8) -> (i8, i32, i32, i1, i32) {
  // Key and value slots are allocated in the entry block.
  // CHECK: llvm.alloca %{{.*}} x i64 : (i32) -> !llvm.ptr
  // CHECK: %[[EMPTY:.*]] = llvm.mlir.zero : !llvm.ptr
  // CHECK: %[[K:.*]] = llvm.zext %[[KEY]] : i32 to i64
  // CHECK: llvm.store %[[K]], %[[KSLOT:.*]] : i64, !llvm.ptr
  // CHECK: %[[V:.*]] = llvm.zext %[[VALUE]] : i8 to i64
  // CHECK: llvm.store %[[V]], %[[VSLOT:.*]] : i64, !llvm.ptr
  // CHECK: %[[A1:.*]] = llvm.call @arcRuntimeIR_assocSet(%[[EMPTY]], %[[KSLOT]], {{.*}}, %[[VSLOT]], {{.*}}) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, i32) -> !llvm.ptr
  // CHECK: %[[A2:.*]] = llvm.call @arcRuntimeIR_assocSetInPlace(%[[A1]], {{.*}}) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, i32) -> !llvm.ptr
  // CHECK: %[[A3:.*]] = llvm.call @arcRuntimeIR_assocDelete(%[[A2]], {{.*}}) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
  // CHECK: %[[A4:.*]] = llvm.call @arcRuntimeIR_assocOwn(%[[A3]]) : (!llvm.ptr) -> !llvm.ptr
  // CHECK: llvm.call @arcRuntimeIR_assocGet(%[[A4]], {{.*}}) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, i32) -> ()
  // CHECK: llvm.call @arcRuntimeIR_assocExists(%[[A4]], {{.*}}) : (!llvm.ptr, !llvm.ptr, i32) -> i32
  // CHECK: llvm.call @arcRuntimeIR_assocSize(%[[A4]]) : (!llvm.ptr) -> i32
  // CHECK: llvm.icmp "eq" %[[A4]], %[[A1]] : !llvm.ptr
  // CHECK: llvm.call @arcRuntimeIR_assocFirst(%[[A4]], {{.*}}) : (!llvm.ptr, !llvm.ptr, i32) -> i32
  // CHECK: llvm.call @arcRuntimeIR_assocNext(%[[A4]], {{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32) -> i32
  %0 = sim.assoc_array.empty : <i8, i32>
  %1 = sim.assoc_array.set %0[%key] = %value : <i8, i32>
  %2 = arc.assoc_array.set_in_place %1[%key] = %value : <i8, i32>
  %3 = sim.assoc_array.delete index %key of %2 : <i8, i32>
  %4 = arc.assoc_array.own %3 : <i8, i32>
  %5 = sim.assoc_array.get %4[%key] : <i8, i32>
  %6 = sim.assoc_array.exists %key in %4 : <i8, i32>
  %7 = sim.assoc_array.size %4 : <i8, i32>
  %8 = arc.assoc_array.identical %4, %1 : <i8, i32>
  %found, %first = sim.assoc_array.first %4 : <i8, i32>
  %found2, %next = sim.assoc_array.next %4[%first] : <i8, i32>
  return %5, %6, %7, %8, %found2 : i8, i32, i32, i1, i32
}

// CHECK-LABEL: llvm.func @ReadMemAssoc
// CHECK-SAME: (%[[MEM:.*]]: !llvm.ptr, %[[START:.*]]: i32)
func.func @ReadMemAssoc(%mem: !sim.assoc_array<i8, i32>, %start: i32) -> !sim.assoc_array<i8, i32> {
  // CHECK: %[[NAME:.*]] = llvm.mlir.addressof @{{.*}} : !llvm.ptr
  // CHECK: %[[KEYBITS:.*]] = llvm.mlir.constant(32 : i32) : i32
  // CHECK: %[[VALUEBITS:.*]] = llvm.mlir.constant(8 : i32) : i32
  // CHECK: %[[BINARY:.*]] = llvm.mlir.constant(1 : i8) : i8
  // CHECK: %[[START64:.*]] = llvm.sext %[[START]] : i32 to i64
  // CHECK: %[[NOFINISH:.*]] = llvm.mlir.constant(-1 : i64) : i64
  // CHECK: %[[RESULT:.*]] = llvm.call @arcRuntimeIR_assocReadMem(%[[MEM]], %[[NAME]], %[[KEYBITS]], %[[VALUEBITS]], %[[BINARY]], %[[START64]], %[[NOFINISH]]) : (!llvm.ptr, !llvm.ptr, i32, i32, i8, i64, i64) -> !llvm.ptr
  // CHECK: llvm.return %[[RESULT]]
  %name = sim.string.literal "mem.bin"
  %0 = sim.sv.readmem %name, %mem start = %start {dimDescending = array<i1: false>, dimLows = array<i64: 0>, isBinary = true} : !sim.assoc_array<i8, i32>
  return %0 : !sim.assoc_array<i8, i32>
}

// CHECK-LABEL: llvm.func @FileIO
func.func @FileIO(%fmt: !sim.fstring) {
  // CHECK: %[[NAME:.*]] = llvm.mlir.addressof @{{.*}} : !llvm.ptr
  // CHECK: %[[MODE:.*]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK: %[[FD:.*]] = llvm.call @arcRuntimeIR_fopen(%[[NAME]], %[[MODE]]) : (!llvm.ptr, i32) -> i32
  %name = sim.string.literal "out.txt"
  %fd = sim.sv.fopen %name mode = w
  // CHECK: %[[STREAM:.*]] = llvm.call @arcRuntimeIR_getFileStream(%[[FD]]) : (i32) -> !llvm.ptr
  %stream = sim.sv.channel_to_output_stream %fd
  // CHECK: llvm.call @arcRuntimeIR_flushStream(%[[STREAM]]) : (!llvm.ptr) -> ()
  sim.flush %stream
  // CHECK: llvm.call @arcRuntimeIR_flushAll() : () -> ()
  sim.sv.fflush_all
  // CHECK: llvm.call @arcRuntimeIR_fclose(%[[FD]]) : (i32) -> ()
  sim.sv.fclose %fd
  return
}

// CHECK-LABEL: llvm.func @IsTerminated
// CHECK-SAME: (%[[STATE:.*]]: !llvm.ptr)
func.func @IsTerminated(%state: !arc.storage) -> i1 {
  %ctx = arc.as_context %state : !arc.storage
  // CHECK-NEXT: %[[GEP:.*]] = llvm.getelementptr %[[STATE]][8] : (!llvm.ptr) -> !llvm.ptr, i8
  // CHECK-NEXT: %[[FLAG:.*]] = llvm.load %[[GEP]] : !llvm.ptr -> i8
  // CHECK-NEXT: %[[ZERO:.*]] = llvm.mlir.constant(0 : i8) : i8
  // CHECK-NEXT: %[[RES:.*]] = llvm.icmp "ne" %[[FLAG]], %[[ZERO]] : i8
  // CHECK-NEXT: llvm.return %[[RES]]
  %0 = arc.is_terminated %ctx
  return %0 : i1
}


// CHECK-LABEL: llvm.func @test_success_eval
// CHECK-SAME: (%[[STATE:.*]]: !llvm.ptr, %[[COND:.*]]: i1)
func.func @test_success_eval(%state: !arc.storage, %cond: i1) {
  %ctx = arc.as_context %state : !arc.storage
  // CHECK-NEXT: %[[GEP:.*]] = llvm.getelementptr %[[STATE]][8] : (!llvm.ptr) -> !llvm.ptr, i8
  // CHECK-NEXT: %[[VAL:.*]] = llvm.mlir.constant(1 : i8) : i8
  // CHECK-NEXT: llvm.store %[[VAL]], %[[GEP]] : i8, !llvm.ptr
  // CHECK-NEXT: llvm.return
  arc.terminate %ctx, true
  return
}

// CHECK-LABEL: llvm.func @test_failure_eval
// CHECK-SAME: (%[[STATE:.*]]: !llvm.ptr, %[[COND:.*]]: i1)
func.func @test_failure_eval(%state: !arc.storage, %cond: i1) {
  %ctx = arc.as_context %state : !arc.storage
  // CHECK-NEXT: %[[GEP_FAIL:.*]] = llvm.getelementptr %[[STATE]][8] : (!llvm.ptr) -> !llvm.ptr, i8
  // CHECK-NEXT: %[[VAL_FAIL:.*]] = llvm.mlir.constant(2 : i8) : i8
  // CHECK-NEXT: llvm.store %[[VAL_FAIL]], %[[GEP_FAIL]] : i8, !llvm.ptr
  // CHECK-NEXT: llvm.return
  arc.terminate %ctx, false
  return
}

// The model is removed. Steps call the model's eval function.
// CHECK-NOT: arc.model
arc.model @fooModelName io !hw.modty<> storageBytes 1234567 eval @fooModelEval {
^bb0(%arg0: !arc.storage):
  arc.alloc_state %arg0 {offset = 16 : i32} : (!arc.storage) -> !arc.state<i42>
}
func.func private @fooModelEval(!arc.storage)

// CHECK-LABEL: llvm.func @SimStep
func.func @SimStep() {
  // CHECK: [[STATE:%.+]] = llvm.call @malloc
  // CHECK: llvm.call @fooModelEval([[STATE]]) : (!llvm.ptr) -> ()
  arc.sim.instantiate @fooModelName as %model {
    arc.sim.step %model : !arc.sim.instance<@fooModelName>
  }
  return
}

// CHECK-LABEL: llvm.func @Strings
// CHECK-SAME: (%[[A:.*]]: !llvm.ptr, %[[B:.*]]: !llvm.ptr, %[[I:.*]]: i32, %[[X:.*]]: i16)
func.func @Strings(%a: !sim.dstring, %b: !sim.dstring, %i: i32, %x: i16) {
  // CHECK: %[[CAT0:.*]] = llvm.call @arcRuntimeIR_stringConcat(%[[A]], %[[B]]) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  // CHECK: %[[CAT1:.*]] = llvm.call @arcRuntimeIR_stringConcat(%[[CAT0]], %[[A]]) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  %0 = sim.string.concat (%a, %b, %a)
  // CHECK: llvm.call @arcRuntimeIR_stringLength(%[[CAT1]]) : (!llvm.ptr) -> i32
  %1 = sim.string.length %0
  // CHECK: %[[CMP:.*]] = llvm.call @arcRuntimeIR_stringCompare(%[[A]], %[[B]]) : (!llvm.ptr, !llvm.ptr) -> i32
  // CHECK: llvm.icmp "slt" %[[CMP]], %{{.*}} : i32
  %2 = sim.string.cmp lt %a, %b : !sim.dstring
  // CHECK: llvm.call @arcRuntimeIR_stringCompare(%[[A]], %[[B]]) : (!llvm.ptr, !llvm.ptr) -> i32
  %3 = sim.string.compare %a, %b
  // CHECK: llvm.call @arcRuntimeIR_stringGet(%[[A]], %[[I]]) : (!llvm.ptr, i32) -> i8
  %4 = sim.string.get %a[%i]
  // CHECK: %[[END:.*]] = llvm.mlir.constant(2147483647 : i32) : i32
  // CHECK: llvm.call @arcRuntimeIR_stringSubstr(%[[A]], %[[I]], %[[END]]) : (!llvm.ptr, i32, i32) -> !llvm.ptr
  %5 = sim.string.substr %a[%i]
  // CHECK: %[[UPPER:.*]] = llvm.mlir.constant(1 : i8) : i8
  // CHECK: llvm.call @arcRuntimeIR_stringChangeCase(%[[A]], %[[UPPER]]) : (!llvm.ptr, i8) -> !llvm.ptr
  %6 = sim.string.toupper %a
  // CHECK: %[[SLOT:.*]] = llvm.alloca
  // CHECK: %[[BITS:.*]] = llvm.mlir.constant(16 : i32) : i32
  // CHECK: llvm.call @arcRuntimeIR_stringFromInt(%[[SLOT]], %[[BITS]]) : (!llvm.ptr, i32) -> !llvm.ptr
  %7 = sim.string.int_to_string %x : i16
  // CHECK: %[[SLOT:.*]] = llvm.alloca %{{.*}} x i64
  // CHECK: llvm.call @arcRuntimeIR_stringToInt(%[[A]], %[[SLOT]], %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32) -> ()
  // CHECK: %[[WORDS:.*]] = llvm.load %[[SLOT]] : !llvm.ptr -> i64
  // CHECK: llvm.trunc %[[WORDS]] : i64 to i16
  %8 = sim.string.string_to_int %a : i16
  // CHECK: llvm.call @arcRuntimeIR_stringFormat(%{{.*}}, %[[A]]) vararg(!llvm.func<ptr (ptr, ...)>) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  %f = sim.fmt.string %a specifierWidth 4 : !sim.dstring
  %9 = sim.string.format_to_string %f
  // CHECK: %[[FMT:.*]] = llvm.mlir.addressof
  // CHECK: %[[SLOT:.*]] = llvm.alloca %{{.*}} x !llvm.ptr
  // CHECK: llvm.store %{{.*}}, %[[SLOT]] : !llvm.ptr, !llvm.ptr
  // CHECK: llvm.call @arcRuntimeIR_valuePlusArgsString(%{{.*}}, %[[SLOT]]) : (!llvm.ptr, !llvm.ptr) -> i8
  // CHECK: llvm.load %[[SLOT]] : !llvm.ptr -> !llvm.ptr
  %10, %11 = sim.plusargs.value "name=%s" : !sim.dstring
  return
}

func.func private @dpi_impl(%arg0: !sim.dstring) -> !sim.dstring

// CHECK-LABEL: llvm.func @UnclockedDPICall
// CHECK-SAME: (%[[A:.*]]: !llvm.ptr)
func.func @UnclockedDPICall(%a: !sim.dstring) -> !sim.dstring {
  // CHECK: %[[RES:.*]] = llvm.call @dpi_impl(%[[A]]) : (!llvm.ptr) -> !llvm.ptr
  // CHECK: llvm.return %[[RES]]
  %0 = sim.func.dpi.call @dpi_impl(%a) : (!sim.dstring) -> !sim.dstring
  return %0 : !sim.dstring
}

// CHECK-LABEL: llvm.func @StateElements
// CHECK-SAME: (%[[S:.*]]: !llvm.ptr, %[[T:.*]]: !llvm.ptr, %[[I:.*]]: i3, %[[J:.*]]: i2, %[[V:.*]]: i8)
func.func @StateElements(%s: !arc.state<!hw.array<5xi8>>, %t: !arc.state<!hw.array<4xi8>>, %i: i3, %j: i2, %v: i8) -> (i8, i8) {
  // Indices that may be out of bounds are checked. Accesses out of bounds go
  // to the first element instead, and read zero or write the element back.
  // CHECK: %[[IDX:.*]] = llvm.zext %[[I]] : i3 to i64
  // CHECK: %[[INBOUNDS:.*]] = llvm.icmp "ult" %[[IDX]], {{.*}} : i64
  // CHECK: %[[PTR:.*]] = llvm.getelementptr %[[S]][0, %[[IDX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<5 x i8>
  // CHECK: %[[SAFE:.*]] = llvm.select %[[INBOUNDS]], %[[PTR]], %[[S]] : i1, !llvm.ptr
  // CHECK: %[[LOAD:.*]] = llvm.load %[[SAFE]] : !llvm.ptr -> i8
  // CHECK: %[[ZERO:.*]] = llvm.mlir.zero : i8
  // CHECK: llvm.select %[[INBOUNDS]], %[[LOAD]], %[[ZERO]] : i1, i8
  %0 = arc.state_read_element %s[%i] : <!hw.array<5xi8>>, i3 -> i8
  // CHECK: %[[INBOUNDS2:.*]] = llvm.icmp "ult"
  // CHECK: %[[SAFE2:.*]] = llvm.select %[[INBOUNDS2]], {{%.+}}, %[[S]] : i1, !llvm.ptr
  // CHECK: %[[OLD:.*]] = llvm.load %[[SAFE2]] : !llvm.ptr -> i8
  // CHECK: %[[NEW:.*]] = llvm.select %[[INBOUNDS2]], %[[V]], %[[OLD]] : i1, i8
  // CHECK: llvm.store %[[NEW]], %[[SAFE2]] : i8, !llvm.ptr
  arc.state_write_element %s[%i] = %v : <!hw.array<5xi8>>, i3, i8
  // Indices that cannot be out of bounds are not checked.
  // CHECK-NOT: llvm.icmp
  // CHECK: %[[PTR2:.*]] = llvm.getelementptr %[[T]][0, {{%.+}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i8>
  // CHECK: llvm.load %[[PTR2]] : !llvm.ptr -> i8
  %1 = arc.state_read_element %t[%j] : <!hw.array<4xi8>>, i2 -> i8
  // CHECK-NOT: llvm.icmp
  // CHECK: llvm.store %[[V]], {{%.+}} : i8, !llvm.ptr
  arc.state_write_element %t[%j] = %v : <!hw.array<4xi8>>, i2, i8
  return %0, %1 : i8, i8
}

// Elements of array references are accessed with the padded element stride of
// the array reference, which differs from the stride of the LLVM array type.
// CHECK-LABEL: llvm.func @ArrayRefStateElements
// CHECK-SAME: (%[[S:.*]]: !llvm.ptr, %[[I:.*]]: i2, %[[V:.*]]: !llvm.struct<(i1, i1, i1)>)
func.func @ArrayRefStateElements(%s: !arc.state<!arc.arrayref<3x!hw.struct<a: i1, b: i1, c: i1>>>, %i: i2, %v: !hw.struct<a: i1, b: i1, c: i1>) -> !hw.struct<a: i1, b: i1, c: i1> {
  // CHECK: %[[IDX:.*]] = llvm.zext %[[I]] : i2 to i64
  // The 3 byte struct is padded to 4 bytes.
  // CHECK: %[[STRIDE:.*]] = llvm.mlir.constant(4 : i64) : i64
  // CHECK: %[[OFFSET:.*]] = llvm.mul %[[IDX]], %[[STRIDE]] : i64
  // CHECK: %[[PTR:.*]] = llvm.getelementptr %[[S]][%[[OFFSET]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  // CHECK: %[[SAFE:.*]] = llvm.select {{%.+}}, %[[PTR]], %[[S]] : i1, !llvm.ptr
  // CHECK: llvm.load %[[SAFE]] : !llvm.ptr -> !llvm.struct<(i1, i1, i1)>
  %0 = arc.state_read_element %s[%i] : <!arc.arrayref<3x!hw.struct<a: i1, b: i1, c: i1>>>, i2 -> !hw.struct<a: i1, b: i1, c: i1>
  // CHECK: llvm.mul {{%.+}}, {{%.+}} : i64
  // CHECK: llvm.getelementptr %[[S]][{{%.+}}] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  // CHECK: %[[NEW:.*]] = llvm.select {{%.+}}, %[[V]], {{%.+}} : i1, !llvm.struct<(i1, i1, i1)>
  // CHECK: llvm.store %[[NEW]], {{%.+}} : !llvm.struct<(i1, i1, i1)>, !llvm.ptr
  arc.state_write_element %s[%i] = %v : <!arc.arrayref<3x!hw.struct<a: i1, b: i1, c: i1>>>, i2, !hw.struct<a: i1, b: i1, c: i1>
  return %0 : !hw.struct<a: i1, b: i1, c: i1>
}

// CHECK-LABEL: llvm.func @ReadMemoryFile
// CHECK-SAME: (%[[NAME:[^:]*]]: !llvm.ptr, %[[MEM:[^:]*]]: !llvm.ptr
func.func @ReadMemoryFile(%name: !sim.dstring, %mem: !arc.arrayref<4xi8>) {
  // CHECK-NOT: llvm.alloca
  // CHECK: llvm.call @arcRuntimeIR_readMem(%[[NAME]], %[[MEM]], {{.*}}) : (!llvm.ptr, !llvm.ptr, i64, i32, i32, i8, i8, i64, i64, i64) -> ()
  arc.arrayref.read_memory_file %name, %mem {lowAddress = 0 : i64} : <4xi8>
  return
}

// Storage offsets beyond the range of constant GEP indices are passed as
// values.
// CHECK-LABEL: llvm.func @LargeStorageOffsets
func.func @LargeStorageOffsets(%arg0: !arc.storage) {
  // CHECK: [[OFFSET:%.+]] = llvm.mlir.constant(536870912 : i64) : i64
  // CHECK: llvm.getelementptr %arg0[[[OFFSET]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %0 = arc.alloc_state %arg0 {offset = 536870912} : (!arc.storage) -> !arc.state<i8>
  // CHECK: [[OFFSET:%.+]] = llvm.mlir.constant(1073741824 : i64) : i64
  // CHECK: llvm.getelementptr %arg0[[[OFFSET]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %1 = arc.alloc_memory %arg0 {offset = 1073741824, stride = 1} : (!arc.storage) -> !arc.memory<4 x i8, i2>
  return
}
