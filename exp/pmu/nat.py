# activation and gates without the compiler's long exact tanh / exp: same values to ~1e-7, far less code
cl("inline float sum8(float8 v)", "inline float th(float x) { return 1 - 2 / (1 + native_exp(2 * x)); }\ninline float sum8(float8 v)")
cl("convert_half(tanh(ga * .25f) * 4 / (1 + exp(-ga)) * tanh(up * .04f) * 25 / XS)", "convert_half(th(ga * .25f) * 4 / (1 + native_exp(-ga)) * th(up * .04f) * 25 / XS)")
cl("as_uint((1 - tanh(f)) * RF1(x) + tanh(g) * RF1(x + H))", "as_uint((1 - th(f)) * RF1(x) + th(g) * RF1(x + H))")
cl("p = 1 / (1 + exp(-p));", "p = 1 / (1 + native_exp(-p));")
