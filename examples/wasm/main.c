// Compiled to a WebAssembly module by the wasm backend
// (`glcc --target=wasm32-unknown-unknown -fbackend=wasm`), then
// instantiated and called by run.mjs — the same flow the
// explorer page's run bar performs in the browser.

int fib(int n) {
    int a = 0, b = 1;
    for (int i = 0; i < n; i++) {
        int t = a + b;
        a = b;
        b = t;
    }
    return a;
}

double avg3(double x, double y, double z) {
    return (x + y + z) / 3.0;
}

int main(void) {
    return fib(10) + (int)avg3(3.0, 6.0, 9.0);
}
