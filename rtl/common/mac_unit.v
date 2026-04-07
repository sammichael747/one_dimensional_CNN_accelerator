// ============================================================================
// Module: mac_unit
// Description: Single Multiply-Accumulate unit for Q8.8 fixed-point.
//              Multiplies two Q8.8 operands -> Q16.16 product,
//              truncates back to Q8.8, and accumulates into a running sum.
//
// Operation:   acc <= acc + truncate(a * b)
//              truncate: arithmetic right-shift by 8, then take lower 16 bits
//
// Control:     clr_acc  — synchronously clears the accumulator
//              en       — enables accumulation on rising clock edge
// ============================================================================

module mac_unit (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        clr_acc,
    input  wire        en,
    input  wire signed [15:0] a,       // input sample  (Q8.8)
    input  wire signed [15:0] b,       // kernel weight (Q8.8)
    output reg  signed [15:0] acc      // accumulated result (Q8.8)
);

    // Full-precision product: Q8.8 * Q8.8 = Q16.16 (32 bits)
    wire signed [31:0] product;
    assign product = a * b;

    // Truncate Q16.16 -> Q8.8: arithmetic right-shift by 8
    // This preserves the sign and aligns the radix point back to bit[7]
    wire signed [15:0] truncated;
    assign truncated = product[23:8];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc <= 16'sd0;
        end else if (clr_acc && en) begin
            acc <= truncated;           // clear + accumulate first product
        end else if (clr_acc) begin
            acc <= 16'sd0;
        end else if (en) begin
            acc <= acc + truncated;
        end
    end

endmodule
