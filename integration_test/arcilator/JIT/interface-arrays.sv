// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s
// REQUIRES: arcilator-jit

// Arrays of interface instances can be connected to interface array ports,
// and passed on to other modules.
interface bus_if;
  logic [7:0] data;
  logic valid;
  modport src(output data, output valid);
  modport dst(input data, input valid);
endinterface

module producer(bus_if.src ports [2]);
  for (genvar i = 0; i < 2; i++) begin : g
    assign ports[i].data = 8'h10 + i;
    assign ports[i].valid = 1'b1;
  end
endmodule

module consumer(bus_if.dst ports [0:1], output logic [7:0] sum);
  assign sum = ports[0].data + ports[1].data;
endmodule

module passthrough(bus_if.dst ports [2], output logic [7:0] sum);
  consumer c(.ports(ports), .sum(sum));
endmodule

module top;
  bus_if buses [2] ();
  logic [7:0] sum0, sum1;
  producer p(.ports(buses));
  consumer c(.ports(buses), .sum(sum0));
  passthrough t(.ports(buses), .sum(sum1));
  // CHECK: sum0=21 sum1=21 valid=11 data1=11
  initial #1 $display("sum0=%h sum1=%h valid=%b%b data1=%h", sum0, sum1,
                      buses[0].valid, buses[1].valid, buses[1].data);
endmodule
