// ============================================================================
// Module: relu
// Description: Hardware ReLU activation for Q8.8 fixed-point values.
//              Passes positive values through, clamps negatives to zero.
//              Implemented as a simple sign-bit mux.
// Format:      16-bit signed Q8.8 (1S + 7I + 8F)
// ============================================================================

module relu (
    input  wire signed [15:0] data_in,
    output wire signed [15:0] data_out
);

    // Sign bit is bit[15]. If negative, output zero; otherwise pass through.
    assign data_out = data_in[15] ? 16'sd0 : data_in;

endmodule
