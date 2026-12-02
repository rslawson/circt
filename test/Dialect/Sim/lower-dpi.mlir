// RUN: circt-opt --sim-lower-dpi-func %s | FileCheck %s
// RUN: circt-opt --sim-lower-dpi-func --sim-lower-dpi-func %s | FileCheck %s

sim.func.dpi @foo(out arg0: i32, in %arg1: i32, return ret: i32)
// CHECK-LABEL:  func.func private @foo(!llvm.ptr, i32) -> i32
// CHECK-LABEL:  func.func @foo_wrapper(%arg0: i32) -> (i32, i32) {
// CHECK-NEXT:    %0 = llvm.mlir.constant(1 : i64) : i64
// CHECK-NEXT:    %1 = llvm.alloca %0 x i32 : (i64) -> !llvm.ptr
// CHECK-NEXT:    %2 = call @foo(%1, %arg0) : (!llvm.ptr, i32) -> i32
// CHECK-NEXT:    %3 = llvm.load %1 : !llvm.ptr -> i32
// CHECK-NEXT:    return %3, %2 : i32, i32
// CHECK-NEXT:   }

// CHECK-LABEL:  func.func @bar_wrapper(%arg0: i32) -> (i32, i32) {
// CHECK-NEXT:    %0 = llvm.mlir.constant(1 : i64) : i64
// CHECK-NEXT:    %1 = llvm.alloca %0 x i32 : (i64) -> !llvm.ptr
// CHECK-NEXT:    %2 = call @bar_c_name(%1, %arg0) : (!llvm.ptr, i32) -> i32
// CHECK-NEXT:    %3 = llvm.load %1 : !llvm.ptr -> i32
// CHECK-NEXT:    return %3, %2 : i32, i32
// CHECK-NEXT:   }
// CHECK-LABEL:  func.func @bar_c_name

sim.func.dpi @bar(out arg0: i32, in %arg1: i32, return ret: i32) attributes {verilogName="bar_c_name"}
func.func @bar_c_name(%arg0: !llvm.ptr, %arg1: i32) -> i32 {
  %0 = arith.constant 0 : i32
  func.return %0 : i32
}

// CHECK-LABEL:  func.func private @baz_c_name(!llvm.ptr, i32) -> i32
// CHECK-LABEL:  func.func @baz_wrapper(%arg0: i32) -> (i32, i32)
// CHECK:     call @baz_c_name(%1, %arg0) : (!llvm.ptr, i32) -> i32
sim.func.dpi @baz(out arg0: i32, in %arg1: i32, return ret: i32) attributes {verilogName="baz_c_name"}

sim.func.dpi @qux(in %arg0: i32, inout %state: i32)
// CHECK-LABEL:  func.func private @qux(i32, !llvm.ptr)
// CHECK-LABEL:  func.func @qux_wrapper(%arg0: i32, %arg1: i32) -> i32 {
// CHECK:         llvm.store %arg1, %{{.*}} : i32, !llvm.ptr
// CHECK:         call @qux(%arg0, %{{.*}}) : (i32, !llvm.ptr) -> ()
// CHECK:         %{{.*}} = llvm.load %{{.*}} : !llvm.ptr -> i32
// CHECK:         return %{{.*}} : i32

sim.func.dpi @open_array_rw(in %wd: !llvm.ptr, ref %rd: !llvm.ptr)
// CHECK-LABEL:  func.func private @open_array_rw(!llvm.ptr, !llvm.ptr)
// CHECK-LABEL:  func.func @open_array_rw_wrapper(%arg0: !llvm.ptr, %arg1: !llvm.ptr) {
// CHECK:         call @open_array_rw(%arg0, %arg1) : (!llvm.ptr, !llvm.ptr) -> ()
// CHECK:         return

// CHECK-LABEL: hw.module @dpi_call
hw.module @dpi_call(in %clock : !seq.clock, in %enable : i1, in %in: i32,
          out o1: i32, out o2: i32, out o3: i32, out o4: i32, out o5: i32, out o6: i32, out o7: i32) {
  // CHECK-NEXT: %0:2 = sim.func.dpi.call @foo_wrapper(%in) clock %clock : (i32) -> (i32, i32)
  // CHECK-NEXT: %1:2 = sim.func.dpi.call @bar_wrapper(%in) : (i32) -> (i32, i32)
  // CHECK-NEXT: %2:2 = sim.func.dpi.call @baz_wrapper(%in) : (i32) -> (i32, i32)
  // CHECK-NEXT: %3 = sim.func.dpi.call @qux_wrapper(%in, %in) : (i32, i32) -> i32
  // CHECK-NEXT: hw.output %0#0, %0#1, %1#0, %1#1, %2#0, %2#1, %3 : i32, i32, i32, i32, i32, i32, i32
  %0, %1 = sim.func.dpi.call @foo(%in) clock %clock : (i32) -> (i32, i32)
  %2, %3 = sim.func.dpi.call @bar(%in) : (i32) -> (i32, i32)
  %4, %5 = sim.func.dpi.call @baz(%in) : (i32) -> (i32, i32)
  %6 = sim.func.dpi.call @qux(%in, %in) : (i32, i32) -> i32

  hw.output %0, %1, %2, %3, %4, %5, %6 : i32, i32, i32, i32, i32, i32, i32
}

// Calls that already reference a `func.func` directly (without a corresponding
// `sim.func.dpi` declaration) should be left alone by the pass. This makes the
// pass idempotent.

// CHECK-LABEL: func.func private @already_lowered
func.func private @already_lowered(%arg0: i32) -> i32

// CHECK-LABEL: hw.module @already_lowered_call
hw.module @already_lowered_call(in %clock : !seq.clock, in %in: i32, out o: i32) {
  // CHECK-NEXT: sim.func.dpi.call @already_lowered(%in) clock %clock : (i32) -> i32
  %0 = sim.func.dpi.call @already_lowered(%in) clock %clock : (i32) -> i32
  hw.output %0 : i32
}

// Strings are passed as is, and returned strings are copied.
// CHECK-LABEL: func.func private @str_c(!sim.dstring) -> !sim.dstring
// CHECK-LABEL: func.func @str_wrapper(%arg0: !sim.dstring) -> !sim.dstring {
// CHECK-NEXT:    %0 = call @str_c(%arg0) : (!sim.dstring) -> !sim.dstring
// CHECK-NEXT:    %1 = sim.fmt.string %0 : !sim.dstring
// CHECK-NEXT:    %2 = sim.string.format_to_string %1
// CHECK-NEXT:    return %2 : !sim.dstring
// CHECK-NEXT:  }
sim.func.dpi @str(in %arg0: !sim.dstring, return ret: !sim.dstring) attributes {verilogName="str_c"}

// DPI functions importing the same C function share its declaration.
// CHECK-LABEL: func.func private @shared_c_name(i64)
// CHECK-NOT:   func.func private @shared_c_name
// CHECK-LABEL: func.func @shared0_wrapper(
// CHECK:         call @shared_c_name(
// CHECK-LABEL: func.func @shared1_wrapper(
// CHECK:         call @shared_c_name(
sim.func.dpi @shared0(in %arg0: i64) attributes {verilogName = "shared_c_name"}
sim.func.dpi @shared1(in %arg0: i64) attributes {verilogName = "shared_c_name"}

// Inputs wider than 64 bits are passed through a pointer to their value.
// CHECK-LABEL: func.func private @wide(i64, !llvm.ptr, !llvm.ptr)
// CHECK-LABEL: func.func @wide_wrapper(%arg0: i64, %arg1: i512) -> i512 {
// CHECK-NEXT:    [[ONE:%.+]] = llvm.mlir.constant(1 : i64) : i64
// CHECK-NEXT:    [[IN:%.+]] = llvm.alloca [[ONE]] x i512 : (i64) -> !llvm.ptr
// CHECK-NEXT:    llvm.store %arg1, [[IN]] : i512, !llvm.ptr
// CHECK-NEXT:    [[ONE:%.+]] = llvm.mlir.constant(1 : i64) : i64
// CHECK-NEXT:    [[OUT:%.+]] = llvm.alloca [[ONE]] x i512 : (i64) -> !llvm.ptr
// CHECK-NEXT:    call @wide(%arg0, [[IN]], [[OUT]]) : (i64, !llvm.ptr, !llvm.ptr) -> ()
// CHECK-NEXT:    [[RESULT:%.+]] = llvm.load [[OUT]] : !llvm.ptr -> i512
// CHECK-NEXT:    return [[RESULT]] : i512
// CHECK-NEXT:  }
sim.func.dpi @wide(in %arg0: i64, in %arg1: i512, out arg2: i512)
