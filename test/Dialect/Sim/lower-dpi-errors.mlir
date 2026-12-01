// RUN: circt-opt --sim-lower-dpi-func %s --verify-diagnostics --split-input-file

// expected-error @below {{references existing func.func @foo_c with incompatible type '() -> ()'; expected '(!llvm.ptr) -> ()'}}
sim.func.dpi @foo(out result: i32) attributes {verilogName = "foo_c"}
func.func @foo_c() {
  func.return
}

hw.module @top() {
  hw.output
}

// -----

sim.func.dpi @mismatch0(in %arg0: i64) attributes {verilogName = "mismatch_c_name"}
// expected-error @below {{imports function `mismatch_c_name` with type '(i32) -> ()', which is also imported with type '(i64) -> ()'}}
sim.func.dpi @mismatch1(in %arg0: i32) attributes {verilogName = "mismatch_c_name"}
