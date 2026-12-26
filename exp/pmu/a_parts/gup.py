cl("""  UP(0, 0) UP(0, 8) UP(1, 0) UP(1, 8) UP(2, 0) UP(2, 8) UP(3, 0) UP(3, 8)
  global float *x = GX""", """  LOOP for (int q = 0; q < 4; q++) { z.s0 = z4[q]; w += q ? 256 : 0; UP(0, 0) UP(0, 8) }
  global float *x = GX""")
cl("float4 z = as_float4(intel_sub_group_block_read4((global const uint *)(GZ + (i * MT + t) * 64))); float f = 0, g = 0;", "float4 z = as_float4(intel_sub_group_block_read4((global const uint *)(GZ + (i * MT + t) * 64))); float z4[4] = {z.s0, z.s1, z.s2, z.s3}; float f = 0, g = 0;")
