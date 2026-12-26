# x / b -> x * (1 / b): a full division is 20 instructions per vector. Only ties can round differently, the same way in every batch
cl("x = rint(x / b); intel_sub_group_block_write2((global uint *)(XI", "x = rint(x * native_recip(b)); intel_sub_group_block_write2((global uint *)(XI")
cl("float b = scale8(q); char8 y8 = convert_char8(rint(q / b));", "float b = scale8(q); char8 y8 = convert_char8(rint(q * native_recip(b)));")
cl("float b = scale8(z); char8 y8 = convert_char8(rint(z / b));", "float b = scale8(z); char8 y8 = convert_char8(rint(z * native_recip(b)));")
cl("v = exp((v - (a ? x : y)) / 48);", "v = native_exp((v - (a ? x : y)) * (1 / 48.f));")
cl("return v / (a ? z : u);", "return v * native_recip(a ? z : u);")
cl("d[0] = as_uint(convert_char4(rint((float4)(u.s0, u.s2, v.s0, v.s2) / m))); d[32] = as_uint(convert_char4(rint((float4)(u.s1, u.s3, v.s1, v.s3) / m)));", "m = native_recip(m); d[0] = as_uint(convert_char4(rint((float4)(u.s0, u.s2, v.s0, v.s2) * m))); d[32] = as_uint(convert_char4(rint((float4)(u.s1, u.s3, v.s1, v.s3) * m)));")
