// Desktop-like load: draw a 2560x1600 frame every 16.7 ms off screen on the render engine; report how long each takes. argv: seconds, shader steps
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <dlfcn.h>
typedef void *P; typedef unsigned U; typedef int I;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static int cmp(const void *a, const void *b) { double x = *(double *)a - *(double *)b; return (x > 0) - (x < 0); }
int main(int c, char **v) {
  P e = dlopen("libEGL.so.1", RTLD_NOW | RTLD_GLOBAL), g = dlopen("libGLESv2.so.2", RTLD_NOW | RTLD_GLOBAL); if (!e || !g) return puts("no EGL"), 1;
#define E(r, n, ...) r (*n)(__VA_ARGS__) = dlsym(e, #n)
#define G(r, n, ...) r (*n)(__VA_ARGS__) = dlsym(g, #n)
  E(P, eglGetProcAddress, const char *); E(U, eglInitialize, P, I *, I *); E(U, eglBindAPI, U); E(U, eglChooseConfig, P, const I *, P *, I, I *); E(P, eglCreateContext, P, P, P, const I *); E(U, eglMakeCurrent, P, P, P, P);
  P (*pd)(U, P, const I *) = eglGetProcAddress("eglGetPlatformDisplayEXT"); P d = pd(0x31DD, 0, 0); if (!d || !eglInitialize(d, 0, 0)) return puts("no display"), 1; eglBindAPI(0x30A0); I at[] = {0x3040, 0x40, 0x3033, 0, 0x3038}, ca[] = {0x3098, 3, 0x3038}, n; P cf = 0; eglChooseConfig(d, at, &cf, 1, &n); P x = eglCreateContext(d, cf, 0, ca); if (!eglMakeCurrent(d, 0, 0, x)) return puts("no context"), 1;
  G(const char *, glGetString, U); G(U, glCreateShader, U); G(void, glShaderSource, U, I, const char **, const I *); G(void, glCompileShader, U); G(U, glCreateProgram, void); G(void, glAttachShader, U, U); G(void, glLinkProgram, U); G(void, glUseProgram, U); G(void, glGenTextures, I, U *); G(void, glBindTexture, U, U); G(void, glTexStorage2D, U, I, U, I, I); G(void, glGenFramebuffers, I, U *); G(void, glBindFramebuffer, U, U); G(void, glFramebufferTexture2D, U, U, U, U, I); G(void, glViewport, I, I, I, I); G(void, glDrawArrays, U, I, I); G(void, glFinish, void); G(I, glGetUniformLocation, U, const char *); G(void, glUniform1i, I, I); G(U, glCheckFramebufferStatus, U); G(U, glGetError, void);
  const char *vs = "#version 300 es\nvoid main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0,1);}", *fs = "#version 300 es\nprecision highp float;uniform int k;out vec4 o;void main(){vec3 a=gl_FragCoord.xyx*.001;for(int i=0;i<k;i++)a=sin(a.yzx*1.7+a);o=vec4(a,1);}";
  U p = glCreateProgram(), s = glCreateShader(0x8B31), f = glCreateShader(0x8B30), t, fb; glShaderSource(s, 1, &vs, 0); glCompileShader(s); glShaderSource(f, 1, &fs, 0); glCompileShader(f); glAttachShader(p, s); glAttachShader(p, f); glLinkProgram(p); glUseProgram(p); glGenTextures(1, &t); glBindTexture(0xDE1, t); glTexStorage2D(0xDE1, 1, 0x8058, 2560, 1600); glGenFramebuffers(1, &fb); glBindFramebuffer(0x8D40, fb); glFramebufferTexture2D(0x8D40, 0x8CE0, 0xDE1, t, 0); glViewport(0, 0, 2560, 1600); glUniform1i(glGetUniformLocation(p, "k"), c > 2 ? atoi(v[2]) : 8);
  double T[20000], end = now() + atof(v[1]) * 1e3, next = now(); int m = 0, late = 0; while (now() < end && m < 20000) { double a = now(); glDrawArrays(4, 0, 3); glFinish(); T[m] = now() - a; late += T[m] > 16.7; m++; next += 1000 / 60.; double w = next - now(); if (w > 0) { struct timespec z = {0, w * 1e6}; nanosleep(&z, 0); } else next = now(); }
  qsort(T, m, sizeof *T, cmp); printf("%s, error %u: %d frames, median %.1f ms, 95%% under %.1f ms, 99%% under %.1f ms, worst %.1f ms, over 16.7 ms: %d\n", glGetString(0x1F01), glGetError(), m, T[m / 2], T[m * 95 / 100], T[m * 99 / 100], T[m - 1], late);
}
