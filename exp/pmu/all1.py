# attn1: keys and values of a block requested together (MODE 1); also those of the thread's next block touched ahead (MODE 2)
a = "    { uint8 k[4]; for (int i = 0; i < 4; i++) k[i] = intel_sub_group_block_read8((global const uint *)(K0 + ph + i * 512)); float ks = KS(K0 + ph);"
V = "uchar8 v[16]; for (int i = 0; i < 16; i++) v[i] = intel_sub_group_block_read_uc8(V0 + ph + i * 128); float vs = KS(V0 + ph);"
cl("    { " + V + " for (int j = 0; j < 3; j++) { SCORE(", "    { for (int j = 0; j < 3; j++) { SCORE(")
cl(a, "    " + V + "      /* requested together with the keys: waiting is what takes time here */\n" + a)
