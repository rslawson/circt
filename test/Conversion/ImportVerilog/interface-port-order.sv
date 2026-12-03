// RUN: circt-verilog --ir-moore %s | FileCheck %s
// REQUIRES: slang

// Internal issue in Slang v3 about jump depending on uninitialised value.
// UNSUPPORTED: valgrind

// Regression test: the ports a module's port list expands to must follow the
// declaration order, including the ports of an interface modport. Modport
// members other than inputs are lowered to reference ports, so the modport
// does not add a driver for members the module does not assign.

interface FooBus #(parameter int unsigned W = 1) ();
  logic [W-1:0] data;
  modport Slave (output data);
endinterface

// The FooBus.Slave modport (output `data`) appears between the regular ports.
//
// CHECK-LABEL: moore.module private @WrapIntf(
// CHECK-SAME:    in %clk_i : !moore.l1
// CHECK-SAME:    in %bus_data : !moore.ref<l32>
// CHECK-SAME:    out out_o : !moore.l64
// CHECK-SAME: ) {
// CHECK:         moore.output %{{.+}} : !moore.l64
// CHECK:       }
module WrapIntf (
  input  logic              clk_i,
  FooBus.Slave              bus,
  output logic [63:0]       out_o
);
  // `bus.data` is left undriven.
  assign out_o = '0;
endmodule

// At the instance call site, the operands of `moore.instance` must also follow
// declaration order. The interface member is passed by reference and has no
// driver.
//
// CHECK-LABEL: moore.module @TopWrapIntf
// CHECK:         %bus_data = moore.variable : <l32>
// CHECK:         %{{.*}} = moore.instance "i_w" @WrapIntf(
// CHECK-SAME:      clk_i: %{{.+}}: !moore.l1
// CHECK-SAME:      bus_data: %bus_data: !moore.ref<l32>
// CHECK-SAME:    ) -> (out_o: !moore.l64)
module TopWrapIntf;
  logic clk;
  FooBus #(.W(32)) bus ();
  WrapIntf i_w (
    .clk_i(clk),
    .bus(bus),
    .out_o()
  );
endmodule
