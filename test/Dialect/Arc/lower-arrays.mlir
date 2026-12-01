// RUN: circt-opt %s -arc-lower-arrays -o - | FileCheck %s

// CHECK-LABEL: @test_func_arg
// CHECK-SAME: %arg0: !arc.arrayref<2xi32>
func.func @test_func_arg(%a: !hw.array<2xi32>, %b: i32) -> i32 {
  return %b : i32
}

// CHECK-LABEL: @test_func_result
// CHECK-SAME: %arg0: !arc.arrayref<2xi32>, %arg1: !arc.arrayref<2xi32>) -> !arc.arrayref<2xi32>
// CHECK: %[[R:.*]] = arc.arrayref.copy %arg0 = %arg1
// CHECK-NEXT: return %[[R]]
func.func @test_func_result(%a: !hw.array<2xi32>) -> !hw.array<2xi32> {
  return %a : !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_func_call
// CHECK-SAME: (%[[ARG0:.*]]: !arc.arrayref<2xi32>, %[[ARG1:.*]]: !arc.arrayref<2xi32>) -> !arc.arrayref<2xi32>
// CHECK-NEXT: %[[CALL:.*]] = call @test_func_result(%[[ARG0]], %[[ARG1]]) : (!arc.arrayref<2xi32>, !arc.arrayref<2xi32>) -> !arc.arrayref<2xi32>
// CHECK-NEXT: return %[[CALL]] : !arc.arrayref<2xi32>
func.func @test_func_call(%a: !hw.array<2xi32>) -> !hw.array<2xi32> {
  %0 = func.call @test_func_result(%a) : (!hw.array<2xi32>) -> !hw.array<2xi32>
  return %0 : !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_aggregate_constant
// CHECK-SAME: (%[[ARG0:.*]]: !arc.arrayref<2xi32>) -> !arc.arrayref<2xi32>
// CHECK-NEXT: %[[ALLOC:.*]] = arc.arrayref.alloc init([0 : i32, 1 : i32]) : <2xi32>
// CHECK-NEXT: %[[COPY:.*]] = arc.arrayref.copy %[[ARG0]] = %[[ALLOC]] : <2xi32>
// CHECK-NEXT: return %[[COPY]] : !arc.arrayref<2xi32>
func.func @test_aggregate_constant() -> !hw.array<2xi32> {
  %0 = hw.aggregate_constant [0 : i32, 1 : i32] : !hw.array<2xi32>
  return %0 : !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_array_get
// CHECK-SAME: (%[[ARG0:.*]]: !arc.arrayref<2xi32>, %[[ARG1:.*]]: i1) -> i32
// CHECK-NEXT: %[[IDX:.*]] = arith.index_castui %[[ARG1]] : i1 to index
// CHECK-NEXT: %[[GET:.*]] = arc.arrayref.get %[[ARG0]][%[[IDX]]] : <2xi32> -> i32
// CHECK-NEXT: return %[[GET]] : i32
func.func @test_array_get(%a: !hw.array<2xi32>, %b: i1) -> i32 {
  %0 = hw.array_get %a[%b] : !hw.array<2xi32>, i1
  return %0 : i32
}

// CHECK-LABEL: func.func @test_array_inject
// CHECK-SAME: (%[[ARG0:.*]]: !arc.arrayref<2xi32>, %[[ARG1:.*]]: !arc.arrayref<2xi32>, %[[ARG2:.*]]: i1, %[[ARG3:.*]]: i32) -> !arc.arrayref<2xi32>
// CHECK-NEXT: %[[IDX:.*]] = arith.index_castui %[[ARG2]] : i1 to index
// CHECK-NEXT: %[[COPY:.*]] = arc.arrayref.copy %[[ARG0]] = %[[ARG1]] : <2xi32>
// CHECK-NEXT: %[[INJ:.*]] = arc.arrayref.inject %[[COPY]][%[[IDX]]], %[[ARG3]] : <2xi32>, i32 -> <2xi32>
// CHECK-NEXT: return %[[INJ]] : !arc.arrayref<2xi32>
func.func @test_array_inject(%a: !hw.array<2xi32>, %b: i1, %c: i32) -> !hw.array<2xi32> {
  %0 = hw.array_inject %a[%b], %c : !hw.array<2xi32>, i1
  return %0 : !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_array_slice
// CHECK-SAME: (%[[ARG0:.*]]: !arc.arrayref<2xi32>, %[[ARG1:.*]]: !arc.arrayref<4xi32>, %[[ARG2:.*]]: i2) -> !arc.arrayref<2xi32>
// CHECK-NEXT: %[[IDX:.*]] = arith.index_castui %[[ARG2]] : i2 to index
// CHECK-NEXT: %[[SLICE:.*]] = arc.arrayref.slice %[[ARG1]][%[[IDX]]] : (!arc.arrayref<4xi32>) -> !arc.arrayref<2xi32>
// CHECK-NEXT: %[[COPY:.*]] = arc.arrayref.copy %[[ARG0]] = %[[SLICE]] : <2xi32>
// CHECK-NEXT: return %[[COPY]] : !arc.arrayref<2xi32>
func.func @test_array_slice(%a: !hw.array<4xi32>, %b: i2) -> !hw.array<2xi32> {
  %0 = hw.array_slice %a[%b] : (!hw.array<4xi32>) -> !hw.array<2xi32>
  return %0 : !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_array_concat
// CHECK-SAME: (%[[ARG0:.*]]: !arc.arrayref<4xi32>, %[[ARG1:.*]]: !arc.arrayref<2xi32>, %[[ARG2:.*]]: !arc.arrayref<2xi32>) -> !arc.arrayref<4xi32>
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : index
// CHECK-NEXT: %[[C2:.*]] = arith.constant 2 : index
// CHECK-NEXT: %[[S2:.*]] = arc.arrayref.slice %[[ARG0]][%[[C2]]] : (!arc.arrayref<4xi32>) -> !arc.arrayref<2xi32>
// CHECK-NEXT: arc.arrayref.copy %[[S2]] = %[[ARG1]] : <2xi32>
// CHECK-NEXT: %[[S0:.*]] = arc.arrayref.slice %[[ARG0]][%[[C0]]] : (!arc.arrayref<4xi32>) -> !arc.arrayref<2xi32>
// CHECK-NEXT: arc.arrayref.copy %[[S0]] = %[[ARG2]] : <2xi32>
// CHECK-NEXT: return %[[ARG0]] : !arc.arrayref<4xi32>
func.func @test_array_concat(%a: !hw.array<2xi32>, %b: !hw.array<2xi32>) -> !hw.array<4xi32> {
  %0 = hw.array_concat %a, %b : !hw.array<2xi32>, !hw.array<2xi32>
  return %0 : !hw.array<4xi32>
}

// CHECK-LABEL: func.func @test_array_create
// CHECK-SAME: (%[[ARG0:.*]]: !arc.arrayref<2xi32>, %[[ARG1:.*]]: i32, %[[ARG2:.*]]: i32) -> !arc.arrayref<2xi32>
// CHECK-NEXT: %[[ALLOC:.*]] = arc.arrayref.alloc : <2xi32>
// CHECK-NEXT: %[[CREATE:.*]] = arc.arrayref.create %[[ALLOC]] = %[[ARG1]], %[[ARG2]] : <2xi32>
// CHECK-NEXT: %[[COPY:.*]] = arc.arrayref.copy %[[ARG0]] = %[[CREATE]] : <2xi32>
// CHECK-NEXT: return %[[COPY]] : !arc.arrayref<2xi32>
func.func @test_array_create(%a: i32, %b: i32) -> !hw.array<2xi32> {
  %0 = hw.array_create %a, %b : i32
  return %0 : !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_storage_get
// CHECK-SAME: -> !arc.state<!arc.arrayref<2xi32>>
// CHECK-NEXT: %0 = arc.storage.get %arg0[0] : !arc.storage -> !arc.state<!arc.arrayref<2xi32>>
// CHECK-NEXT: return %0 : !arc.state<!arc.arrayref<2xi32>>
func.func @test_storage_get(%a: !arc.storage) -> !arc.state<!hw.array<2xi32>> {
  %0 = arc.storage.get %a[0] : !arc.storage -> !arc.state<!hw.array<2xi32>>
  return %0 : !arc.state<!hw.array<2xi32>>
}

// CHECK-LABEL: func.func @test_mux
// CHECK-NEXT: %[[S:.*]] = arith.select %arg3, %arg1, %arg2 : !arc.arrayref<2xi32>
// CHECK-NEXT: %[[R:.*]] = arc.arrayref.copy %arg0 = %[[S]]
// CHECK-NEXT: return %[[R]]
func.func @test_mux(%a: !hw.array<2xi32>, %b: !hw.array<2xi32>, %c: i1) -> !hw.array<2xi32> {
  %r = comb.mux %c, %a, %b : !hw.array<2xi32>
  return %r : !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_alloc_state
// CHECK: arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!arc.arrayref<2xi32>>
func.func @test_alloc_state(%arg0: !arc.storage) -> !arc.state<!hw.array<2xi32>> {
  %0 = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.array<2xi32>>
  return %0 : !arc.state<!hw.array<2xi32>>
}

// CHECK-LABEL: func.func @test_state_read
// CHECK: %[[X:.*]] = arc.state_read %arg1 : <!arc.arrayref<2xi32>>
// CHECK: %[[R:.*]] = arc.arrayref.copy %arg0 = %[[X]] : <2xi32>
// CHECK: return %[[R]]
func.func @test_state_read(%arg0: !arc.state<!hw.array<2xi32>>) -> !hw.array<2xi32> {
  %0 = arc.state_read %arg0 : <!hw.array<2xi32>>
  return %0 : !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_state_write
// CHECK: arc.state_write %arg0 = %arg1 : <!arc.arrayref<2xi32>>
func.func @test_state_write(%arg0: !arc.state<!hw.array<2xi32>>, %arg1: !hw.array<2xi32>) {
  arc.state_write %arg0 = %arg1 : <!hw.array<2xi32>>
  return
}

// CHECK-LABEL: func.func @test_nested_array_arg
// CHECK-SAME: (%arg0: !hw.array<3xarray<2xi32>>)
// CHECK-SAME: -> !hw.array<3xarray<2xi32>>
// CHECK-NEXT: return
func.func @test_nested_array_arg(%a: !hw.array<3x!hw.array<2xi32>>) -> !hw.array<3x!hw.array<2xi32>> {
  return %a : !hw.array<3x!hw.array<2xi32>>
}

// CHECK-LABEL: func.func @test_nested_array_get
// CHECK-SAME: (%[[SRET:.*]]: !arc.arrayref<2xi32>, %[[ARG1:.*]]: !hw.array<3xarray<2xi32>>, %[[ARG2:.*]]: i2) -> !arc.arrayref<2xi32>
// CHECK-NEXT: %[[GET:.*]] = hw.array_get %[[ARG1]][%[[ARG2]]] : !hw.array<3xarray<2xi32>>, i2
// CHECK-NEXT: %[[FROM:.*]] = arc.arrayref.from_array %[[SRET]] = %[[GET]] : <2xi32>, !hw.array<2xi32>
// CHECK-NEXT: return %[[FROM]] : !arc.arrayref<2xi32>
func.func @test_nested_array_get(%a: !hw.array<3x!hw.array<2xi32>>, %b: i2) -> !hw.array<2xi32> {
  %0 = hw.array_get %a[%b] : !hw.array<3x!hw.array<2xi32>>, i2
  return %0 : !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_nested_array_create
// CHECK-SAME: (%[[ARG1:.*]]: !arc.arrayref<2xi32>, %[[ARG2:.*]]: !arc.arrayref<2xi32>, %[[ARG3:.*]]: !arc.arrayref<2xi32>) -> !hw.array<3xarray<2xi32>>
// CHECK-NEXT: %[[TO0:.*]] = arc.arrayref.to_array %[[ARG3]] : (!arc.arrayref<2xi32>) -> !hw.array<2xi32>
// CHECK-NEXT: %[[TO1:.*]] = arc.arrayref.to_array %[[ARG2]] : (!arc.arrayref<2xi32>) -> !hw.array<2xi32>
// CHECK-NEXT: %[[TO2:.*]] = arc.arrayref.to_array %[[ARG1]] : (!arc.arrayref<2xi32>) -> !hw.array<2xi32>
// CHECK-NEXT: %[[CREATE:.*]] = hw.array_create %[[TO2]], %[[TO1]], %[[TO0]] : !hw.array<2xi32>
// CHECK-NEXT: return %[[CREATE]] : !hw.array<3xarray<2xi32>>
func.func @test_nested_array_create(%a: !hw.array<2xi32>, %b: !hw.array<2xi32>, %c: !hw.array<2xi32>) -> !hw.array<3x!hw.array<2xi32>> {
  %0 = hw.array_create %a, %b, %c : !hw.array<2xi32>
  return %0 : !hw.array<3x!hw.array<2xi32>>
}

// CHECK-LABEL: func.func @test_nested_array_inject
// CHECK-SAME: (%[[ARG1:.*]]: !hw.array<3xarray<2xi32>>, %[[ARG2:.*]]: i2, %[[ARG3:.*]]: !arc.arrayref<2xi32>) -> !hw.array<3xarray<2xi32>>
// CHECK-NEXT: %[[TO:.*]] = arc.arrayref.to_array %[[ARG3]] : (!arc.arrayref<2xi32>) -> !hw.array<2xi32>
// CHECK-NEXT: %[[INJ:.*]] = hw.array_inject %[[ARG1]][%[[ARG2]]], %[[TO]] : !hw.array<3xarray<2xi32>>, i2
// CHECK-NEXT: return %[[INJ]] : !hw.array<3xarray<2xi32>>
func.func @test_nested_array_inject(%a: !hw.array<3x!hw.array<2xi32>>, %b: i2, %c: !hw.array<2xi32>) -> !hw.array<3x!hw.array<2xi32>> {
  %0 = hw.array_inject %a[%b], %c : !hw.array<3x!hw.array<2xi32>>, i2
  return %0 : !hw.array<3x!hw.array<2xi32>>
}

// Functions with multiple blocks, for example lowered coroutines, convert
// arrays passed between blocks.
// CHECK-LABEL: func.func @MultipleBlocks
// CHECK-SAME: ([[OUT:%.+]]: !arc.arrayref<2xi8>, [[A:%.+]]: !arc.arrayref<2xi8>, [[B:%.+]]: !arc.arrayref<2xi8>, [[C:%.+]]: i1)
// CHECK:   cf.cond_br [[C]], ^[[BB1:.+]]([[A]] : !arc.arrayref<2xi8>), ^[[BB1]]([[B]] : !arc.arrayref<2xi8>)
// CHECK: ^[[BB1]]([[X:%.+]]: !arc.arrayref<2xi8>):
// CHECK:   [[RES:%.+]] = arc.arrayref.copy [[OUT]] = [[X]]
// CHECK:   return [[RES]] : !arc.arrayref<2xi8>
func.func @MultipleBlocks(%a: !hw.array<2xi8>, %b: !hw.array<2xi8>, %c: i1) -> !hw.array<2xi8> {
  cf.cond_br %c, ^bb1(%a : !hw.array<2xi8>), ^bb1(%b : !hw.array<2xi8>)
^bb1(%x: !hw.array<2xi8>):
  return %x : !hw.array<2xi8>
}

// Identical blocks are not merged, which would turn the format strings of the
// prints into block arguments.
// CHECK-LABEL: func.func @DontMergeBlocks
func.func @DontMergeBlocks(%arg0: i1) {
  // CHECK: cf.cond_br %arg0, ^[[BB1:.+]], ^[[BB2:.+]]
  // CHECK: ^[[BB1]]:
  // CHECK:   sim.proc.print [[A:%.+]]
  // CHECK: ^[[BB2]]:
  // CHECK:   sim.proc.print [[B:%.+]]
  %a = sim.fmt.literal "a"
  %b = sim.fmt.literal "b"
  cf.cond_br %arg0, ^bb1, ^bb2
^bb1:
  sim.proc.print %a
  cf.br ^bb3
^bb2:
  sim.proc.print %b
  cf.br ^bb3
^bb3:
  return
}

// CHECK-LABEL: func.func @StateElements
// CHECK-SAME: (%arg0: !arc.state<!arc.arrayref<5xi8>>, %arg1: i3, %arg2: i8)
func.func @StateElements(%arg0: !arc.state<!hw.array<5xi8>>, %arg1: i3, %arg2: i8) -> i8 {
  // CHECK: arc.state_read_element %arg0[%arg1] : <!arc.arrayref<5xi8>>, i3 -> i8
  %0 = arc.state_read_element %arg0[%arg1] : <!hw.array<5xi8>>, i3 -> i8
  // CHECK: arc.state_write_element %arg0[%arg1] = %arg2 : <!arc.arrayref<5xi8>>, i3, i8
  arc.state_write_element %arg0[%arg1] = %arg2 : <!hw.array<5xi8>>, i3, i8
  return %0 : i8
}

// Memories loaded from files are updated in place on a copy.
// CHECK-LABEL: func.func @ReadMem
// CHECK-SAME: (%arg0: !arc.arrayref<4xi8>, %arg1: !arc.arrayref<4xi8>, %arg2: !sim.dstring)
func.func @ReadMem(%mem: !hw.array<4xi8>, %name: !sim.dstring) -> !hw.array<4xi8> {
  // CHECK: [[COPY:%.+]] = arc.arrayref.copy %arg0 = %arg1
  // CHECK: arc.arrayref.read_memory_file %arg2, [[COPY]] {descending = true, isBinary = true, lowAddress = 2 : i64} : <4xi8>
  // CHECK: return [[COPY]]
  %0 = sim.sv.readmem %name, %mem {isBinary = true, dimDescending = array<i1: true>, dimLows = array<i64: 2>} : !hw.array<4xi8>
  return %0 : !hw.array<4xi8>
}

// Nested arrays remain arrays, so functions return them by value rather than
// through an additional argument.
// CHECK-LABEL: func.func @test_nested_array_result(%arg0: !hw.array<2xarray<2xi8>>) -> !hw.array<2xarray<2xi8>>
// CHECK-NEXT:    return %arg0
func.func @test_nested_array_result(%a: !hw.array<2xarray<2xi8>>) -> !hw.array<2xarray<2xi8>> {
  return %a : !hw.array<2xarray<2xi8>>
}

// CHECK-LABEL: func.func @test_nested_array_call(%arg0: !hw.array<2xarray<2xi8>>) -> !hw.array<2xarray<2xi8>>
// CHECK-NEXT:    [[R:%.+]] = call @test_nested_array_result(%arg0) : (!hw.array<2xarray<2xi8>>) -> !hw.array<2xarray<2xi8>>
// CHECK-NEXT:    return [[R]]
func.func @test_nested_array_call(%a: !hw.array<2xarray<2xi8>>) -> !hw.array<2xarray<2xi8>> {
  %0 = func.call @test_nested_array_result(%a) : (!hw.array<2xarray<2xi8>>) -> !hw.array<2xarray<2xi8>>
  return %0 : !hw.array<2xarray<2xi8>>
}

// Memories loaded from files that are read from a state and written back to
// it are updated in place in the state.
// CHECK-LABEL: func.func @ReadMemInPlace
// CHECK-SAME: (%arg0: !arc.state<!arc.arrayref<4xi8>>, %arg1: !sim.dstring)
func.func @ReadMemInPlace(%state: !arc.state<!hw.array<4xi8>>, %name: !sim.dstring) {
  // CHECK-NEXT: [[MEM:%.+]] = arc.state_read %arg0 : <!arc.arrayref<4xi8>>
  // CHECK-NEXT: arc.arrayref.read_memory_file %arg1, [[MEM]]
  // CHECK-NEXT: return
  %0 = arc.state_read %state : <!hw.array<4xi8>>
  %1 = sim.sv.readmem %name, %0 {dimDescending = array<i1: true>, dimLows = array<i64: 0>} : !hw.array<4xi8>
  arc.state_write %state = %1 : <!hw.array<4xi8>>
  return
}

// Elements of arrays read from a state are read directly from the state.
// CHECK-LABEL: func.func @ReadStateElements
func.func @ReadStateElements(%state: !arc.state<!hw.array<4xi8>>, %idx: i2, %v: !hw.array<4xi8>) -> (i8, i8) {
  // CHECK: [[COPY:%.+]] = arc.arrayref.copy
  // CHECK-NEXT: [[A:%.+]] = arc.state_read_element %arg0[%arg1]
  %0 = arc.state_read %state : <!hw.array<4xi8>>
  %1 = hw.array_get %0[%idx] : !hw.array<4xi8>, i2
  // An intervening write prevents reading the element directly.
  // CHECK-NEXT: arc.state_write %arg0
  // CHECK: [[B:%.+]] = arc.arrayref.get [[COPY]][
  arc.state_write %state = %v : <!hw.array<4xi8>>
  %2 = hw.array_get %0[%idx] : !hw.array<4xi8>, i2
  // CHECK: return [[A]], [[B]]
  return %1, %2 : i8, i8
}

// Elements of states holding nested arrays remain arrays, and are converted
// from and to array references for their users and producers.
// CHECK-LABEL: func.func @NestedStateElements
func.func @NestedStateElements(%state: !arc.state<!hw.array<2xarray<3xi8>>>, %idx: i1, %j: i2) -> i8 {
  // CHECK: [[ELEM:%.+]] = arc.state_read_element %arg0[%arg1] : <!hw.array<2xarray<3xi8>>>, i1 -> !hw.array<3xi8>
  // CHECK: arc.arrayref.from_array {{%.+}} = [[ELEM]]
  // CHECK: arc.arrayref.get
  // CHECK: [[BACK:%.+]] = arc.arrayref.to_array
  // CHECK: arc.state_write_element %arg0[%arg1] = [[BACK]] : <!hw.array<2xarray<3xi8>>>, i1, !hw.array<3xi8>
  %0 = arc.state_read_element %state[%idx] : <!hw.array<2xarray<3xi8>>>, i1 -> !hw.array<3xi8>
  %1 = hw.array_get %0[%j] : !hw.array<3xi8>, i2
  %2 = hw.array_inject %0[%j], %1 : !hw.array<3xi8>, i2
  arc.state_write_element %state[%idx] = %2 : <!hw.array<2xarray<3xi8>>>, i1, !hw.array<3xi8>
  return %1 : i8
}

// The inputs, results, and body of `arc.execute` are converted.
// CHECK-LABEL: func.func @Execute
// CHECK: arc.execute (%arg1, %arg2 : !arc.arrayref<2xi8>, i8) -> (!arc.arrayref<2xi8>) {
// CHECK: ^bb0({{%.+}}: !arc.arrayref<2xi8>, {{%.+}}: i8):
// CHECK:   arc.output {{%.+}} : !arc.arrayref<2xi8>
func.func @Execute(%a: !hw.array<2xi8>, %v: i8) -> !hw.array<2xi8> {
  %0 = arc.execute (%a, %v : !hw.array<2xi8>, i8) -> (!hw.array<2xi8>) {
  ^bb0(%arg0: !hw.array<2xi8>, %w: i8):
    %c0 = hw.constant 0 : i1
    %1 = hw.array_inject %arg0[%c0], %w : !hw.array<2xi8>, i1
    arc.output %1 : !hw.array<2xi8>
  }
  return %0 : !hw.array<2xi8>
}
