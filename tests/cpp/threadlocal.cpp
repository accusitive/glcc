// Thread-local storage: plain thread_local / GNU __thread variables,
// variable templates, static data members, function-local statics, and
// extern variables defined in another TU (threadlocal_part.cpp). The
// worker thread must see fresh per-thread values, not main's.
#include <cstdio>

extern "C" {
typedef unsigned long a_pthread;
int pthread_create(a_pthread *, const void *, void *(*)(void *), void *);
int pthread_join(a_pthread, void **);
}

__thread int gx = 1;
thread_local int lx = 2;
static __thread int sgx = 3;
template <class T> __thread T tv = 10;
template <class T> thread_local T tl = 10;
template <class T> T nt = 10;

struct S {
  static thread_local int m;
  static __thread int gm;
};
thread_local int S::m = 4;
__thread int S::gm = 5;

extern thread_local int ext_tl;   // constant-initialized in the part TU
extern thread_local int dyn_ext;  // dynamically initialized there

static int counter;
int compute() { return ++counter * 7; }
thread_local int dx = compute();

int dyn_local() {
  static thread_local int v = [] { static int n = 0; return ++n * 10; }();
  return v;
}

int w_gx, w_lx, w_tv, w_tl, w_nt, w_m, w_gm, w_ext, w_dyn, w_dx, w_local;
void *worker(void *) {
  w_gx = gx;
  w_lx = lx;
  w_tv = tv<int>;
  w_tl = tl<int>;
  w_nt = nt<int>;
  w_m = S::m;
  w_gm = S::gm;
  w_ext = ext_tl;
  w_dyn = dyn_ext;
  w_dx = dx;
  w_local = dyn_local();
  gx = 91;
  tv<int> = 92;
  return nullptr;
}

int main() {
  gx = 21;
  lx = 22;
  tv<int> = 23;
  tl<int> = 24;
  nt<int> = 25;
  S::m = 26;
  S::gm = 27;
  std::printf("main %d %d %d %d %d %d %d %d %d %d %d %d\n", gx, lx, sgx, dx,
              tv<int>, tl<int>, nt<int>, S::m, S::gm, ext_tl, dyn_ext,
              dyn_local());
  a_pthread th;
  pthread_create(&th, nullptr, worker, nullptr);
  pthread_join(th, nullptr);
  std::printf("work %d %d %d %d %d %d %d %d %d %d %d\n", w_gx, w_lx, w_tv, w_tl,
              w_nt, w_m, w_gm, w_ext, w_dyn, w_dx, w_local);
  std::printf("main2 %d %d %d %d %d\n", gx, tv<int>, tl<int>, dx, dyn_local());
  return 0;
}
