// RUN: circt-opt %s --arc-split-funcs=split-bound=2 | FileCheck %s

func.func @Simple(%arg1: i4, %arg2: i4) -> (i4) {
    // CHECK-LABEL: func.func @Simple_split_func0(%arg0: i4, %arg1: i4) -> (i4, i4) {
    // CHECK-NEXT: [[OP0:%.+]] = comb.add %arg0, %arg1 : i4
    // CHECK-NEXT: [[OP1:%.+]] = comb.xor %arg0, %arg1 : i4
    // CHECK-NEXT: return [[OP0]], [[OP1]] : i4, i4
    // CHECK-NEXT: }
    %0 = comb.add %arg1, %arg2 : i4
    %1 = comb.xor %arg1, %arg2 : i4
    // CHECK-LABEL: func.func @Simple_split_func1(%arg0: i4, %arg1: i4) -> (i4, i4) {
    // CHECK-NEXT: [[CALL0:%.+]]:2 = call @Simple_split_func0(%arg0, %arg1) : (i4, i4) -> (i4, i4)
    // CHECK-NEXT: [[OP2:%.+]] = comb.and %arg0, %arg1 : i4
    // CHECK-NEXT: [[OP3:%.+]] = comb.add [[CALL0]]#0, [[CALL0]]#1 : i4
    // CHECK-NEXT: return [[OP2]], [[OP3]] : i4, i4
    // CHECK-NEXT: }
    %2 = comb.and %arg1, %arg2 : i4
    %3 = comb.add %0, %1 : i4
    // CHECK-LABEL: func.func @Simple(%arg0: i4, %arg1: i4) -> i4 {
    // CHECK-NEXT: [[CALL1:%.+]]:2 = call @Simple_split_func1(%arg0, %arg1) : (i4, i4) -> (i4, i4)
    // CHECK-NEXT: [[OP5:%.+]] = comb.add [[CALL1]]#0, [[CALL1]]#1 : i4
    // CHECK-NEXT: return [[OP5]] : i4
    // CHECK-NEXT: }
    %4 = comb.add %2, %3 : i4
    return %4 : i4
}

func.func @LongReuse(%arg1: i4, %arg2: i4) -> (i4) {
    // CHECK-LABEL: func.func @LongReuse_split_func0(%arg0: i4, %arg1: i4) -> (i4, i4) {
    // CHECK-NEXT: [[OP0:%.+]] = comb.add %arg0, %arg1 : i4
    // CHECK-NEXT: [[OP1:%.+]] = comb.xor %arg0, %arg1 : i4
    // CHECK-NEXT: return [[OP0]], [[OP1]] : i4, i4
    // CHECK-NEXT: }
    %0 = comb.add %arg1, %arg2 : i4
    %1 = comb.xor %arg1, %arg2 : i4
    // CHECK-LABEL: func.func @LongReuse_split_func1(%arg0: i4, %arg1: i4) -> (i4, i4) {
    // CHECK-NEXT: [[CALL0:%.+]]:2 = call @LongReuse_split_func0(%arg0, %arg1) : (i4, i4) -> (i4, i4)
    // CHECK-NEXT: [[OP2:%.+]] = comb.and %arg0, %arg1 : i4
    // CHECK-NEXT: [[OP3:%.+]] = comb.or %arg0, %arg1 : i4
    // CHECK-NEXT: return [[CALL0]]#0, [[CALL0]]#1 : i4, i4
    // CHECK-NEXT: }
    %2 = comb.and %arg1, %arg2 : i4
    %3 = comb.or %arg1, %arg2 : i4
    // CHECK-LABEL: func.func @LongReuse(%arg0: i4, %arg1: i4) -> i4 {
    // CHECK-NEXT: [[CALL1:%.+]]:2 = call @LongReuse_split_func1(%arg0, %arg1) : (i4, i4) -> (i4, i4)
    // CHECK-NEXT: [[OP5:%.+]] = comb.add [[CALL1]]#0, [[CALL1]]#1 : i4
    // CHECK-NEXT: return [[OP5]] : i4
    // CHECK-NEXT: }
    %4 = comb.add %0, %1 : i4
    return %4 : i4
}

// Ignore extern functions
// CHECK-LABEL: func.func private @extern()
func.func private @extern()

// The eval functions of models are split into functions called from the eval
// function. Values used across functions are passed through states added to
// the end of the model's storage, and storage accesses and constants are
// recreated in each function.
// CHECK-LABEL: arc.model @Model io !hw.modty<> storageBytes 4 eval @Model_eval {
// CHECK-LABEL: func.func private @Model_eval0(%arg0: !arc.storage) {
// CHECK-NEXT:    [[S0:%.+]] = arc.storage.get %arg0[0] : !arc.storage -> !arc.state<i8>
// CHECK-NEXT:    [[C1:%.+]] = hw.constant 1 : i8
// CHECK-NEXT:    [[T2:%.+]] = arc.storage.get %arg0[2] : !arc.storage -> !arc.state<i8>
// CHECK-NEXT:    [[V0:%.+]] = arc.state_read [[S0]] : <i8>
// CHECK-NEXT:    [[V1:%.+]] = comb.add [[V0]], [[C1]] : i8
// CHECK-NEXT:    arc.state_write [[T2]] = [[V1]] : <i8>
// CHECK-NEXT:    return
// CHECK-LABEL: func.func private @Model_eval1(%arg0: !arc.storage) {
// CHECK-NEXT:    [[T2:%.+]] = arc.storage.get %arg0[2] : !arc.storage -> !arc.state<i8>
// CHECK-NEXT:    [[S1:%.+]] = arc.storage.get %arg0[1] : !arc.storage -> !arc.state<i8>
// CHECK-NEXT:    [[T3:%.+]] = arc.storage.get %arg0[3] : !arc.storage -> !arc.state<i8>
// CHECK-NEXT:    [[V1:%.+]] = arc.state_read [[T2]] : <i8>
// CHECK-NEXT:    [[V2:%.+]] = comb.mul [[V1]], [[V1]] : i8
// CHECK-NEXT:    arc.state_write [[S1]] = [[V2]] : <i8>
// CHECK-NEXT:    arc.state_write [[T3]] = [[V2]] : <i8>
// CHECK-NEXT:    return
// CHECK-LABEL: func.func private @Model_eval2(%arg0: !arc.storage) {
// CHECK-NEXT:    [[T3:%.+]] = arc.storage.get %arg0[3] : !arc.storage -> !arc.state<i8>
// CHECK-NEXT:    [[T2:%.+]] = arc.storage.get %arg0[2] : !arc.storage -> !arc.state<i8>
// CHECK-NEXT:    [[S0:%.+]] = arc.storage.get %arg0[0] : !arc.storage -> !arc.state<i8>
// CHECK-NEXT:    [[V2:%.+]] = arc.state_read [[T3]] : <i8>
// CHECK-NEXT:    [[V1:%.+]] = arc.state_read [[T2]] : <i8>
// CHECK-NEXT:    [[V3:%.+]] = comb.xor [[V1]], [[V2]] : i8
// CHECK-NEXT:    arc.state_write [[S0]] = [[V3]] : <i8>
// CHECK-NEXT:    return
// CHECK-LABEL: func.func @Model_eval(%arg0: !arc.storage) {
// CHECK:         call @Model_eval0(%arg0) : (!arc.storage) -> ()
// CHECK-NEXT:    call @Model_eval1(%arg0) : (!arc.storage) -> ()
// CHECK-NEXT:    call @Model_eval2(%arg0) : (!arc.storage) -> ()
// CHECK-NEXT:    return
arc.model @Model io !hw.modty<> storageBytes 2 eval @Model_eval {
^bb0(%arg0: !arc.storage):
  arc.alloc_state %arg0 {offset = 0 : i32} : (!arc.storage) -> !arc.state<i8>
  arc.alloc_state %arg0 {offset = 1 : i32} : (!arc.storage) -> !arc.state<i8>
}
func.func @Model_eval(%arg0: !arc.storage) {
  %s0 = arc.storage.get %arg0[0] : !arc.storage -> !arc.state<i8>
  %s1 = arc.storage.get %arg0[1] : !arc.storage -> !arc.state<i8>
  %c1_i8 = hw.constant 1 : i8
  %0 = arc.state_read %s0 : <i8>
  %1 = comb.add %0, %c1_i8 : i8
  %2 = comb.mul %1, %1 : i8
  arc.state_write %s1 = %2 : <i8>
  %3 = comb.xor %1, %2 : i8
  arc.state_write %s0 = %3 : <i8>
  return
}

// Eval functions that fit into a single function are left alone.
// CHECK-LABEL: func.func @SmallModel_eval
// CHECK-NOT:     call
arc.model @SmallModel io !hw.modty<> storageBytes 1 eval @SmallModel_eval {
^bb0(%arg0: !arc.storage):
  arc.alloc_state %arg0 {offset = 0 : i32} : (!arc.storage) -> !arc.state<i8>
}
func.func @SmallModel_eval(%arg0: !arc.storage) {
  %s0 = arc.storage.get %arg0[0] : !arc.storage -> !arc.state<i8>
  %0 = arc.state_read %s0 : <i8>
  arc.state_write %s0 = %0 : <i8>
  return
}
