// Smoke-test crate for rustc_codegen_glcc: no_std cdylib exercising
// the subset the backend lowers today. Loaded by main.c.
#![no_std]
#![crate_type = "cdylib"]

extern "C" {
    fn abort() -> !;
}

// At -O0 the linked core panic machinery references the EH
// personality even under panic=abort (the LLVM backend behaves the
// same); provide a dummy so the cdylib links standalone. It is
// never called: panic paths abort through the handler below.
#[no_mangle]
pub extern "C" fn rust_eh_personality() {}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { abort() }
}

#[no_mangle]
pub extern "C" fn add(a: i32, b: i32) -> i32 {
    a + b
}

#[no_mangle]
pub extern "C" fn sum_to(n: i32) -> i32 {
    let mut s = 0;
    let mut i = 1;
    while i <= n {
        s += i;
        i += 1;
    }
    s
}

#[repr(C)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

#[no_mangle]
pub extern "C" fn make_point() -> Point {
    Point { x: 3, y: 4 }
}

#[no_mangle]
pub extern "C" fn point_sum(p: Point) -> i32 {
    p.x + p.y
}

#[no_mangle]
pub extern "C" fn dist2(p: Point) -> i32 {
    p.x * p.x + p.y * p.y
}

pub enum Shape {
    Dot,
    Circle(i32),
    Rect(i32, i32),
}

#[no_mangle]
pub extern "C" fn shape_area_code(s: i32) -> i32 {
    let s = match s {
        0 => Shape::Dot,
        1 => Shape::Circle(10),
        _ => Shape::Rect(3, 5),
    };
    match s {
        Shape::Dot => 0,
        Shape::Circle(r) => r * r,
        Shape::Rect(w, h) => w * h,
    }
}

#[no_mangle]
pub extern "C" fn fcalc(a: f64, b: f64) -> f64 {
    a * b + a / b
}

#[no_mangle]
pub extern "C" fn flt_cmp(a: f64, b: f64) -> i32 {
    if a < b {
        -1
    } else if a > b {
        1
    } else {
        0
    }
}

static mut COUNTER: i32 = 40;

#[no_mangle]
pub extern "C" fn bump() -> i32 {
    unsafe {
        COUNTER += 2;
        COUNTER
    }
}

#[no_mangle]
pub extern "C" fn slice_sum(s: *const i32, n: usize) -> i32 {
    let slice = unsafe { core::slice::from_raw_parts(s, n) };
    let mut t = 0;
    for v in slice {
        t += *v;
    }
    t
}

#[no_mangle]
pub extern "C" fn array_sum() -> i32 {
    let a = [1, 2, 3, 4];
    let mut t = 0;
    for v in a {
        t += v;
    }
    t
}

#[no_mangle]
pub extern "C" fn fib(n: i32) -> i32 {
    if n < 2 {
        n
    } else {
        fib(n - 1) + fib(n - 2)
    }
}

#[no_mangle]
pub extern "C" fn divmod(a: i32, b: i32) -> i32 {
    (a / b) * 100 + (a % b)
}

#[no_mangle]
pub extern "C" fn udivmod(a: u32, b: u32) -> u32 {
    (a / b) * 100 + (a % b)
}

#[no_mangle]
pub extern "C" fn str_len() -> usize {
    "hello, glcc".len()
}

#[no_mangle]
pub extern "C" fn str_byte(i: usize) -> u8 {
    b"glcc!"[i]
}

#[no_mangle]
pub extern "C" fn use_fn_ptr() -> i32 {
    fn sq(x: i32) -> i32 {
        x * x
    }
    let f: fn(i32) -> i32 = sq;
    f(9)
}

#[no_mangle]
pub extern "C" fn shifts(a: u32, b: u32) -> u32 {
    (a << b) | (a >> 2)
}

#[no_mangle]
pub extern "C" fn deref_field(s: *const i32, n: usize) -> i32 {
    let sl = unsafe { core::slice::from_raw_parts(s, n) };
    sl.iter().as_slice()[0]
}

#[no_mangle]
pub extern "C" fn char_at() -> i32 {
    'a' as i32 + ('\u{1f600}' as i32)
}

#[no_mangle]
pub extern "C" fn bool_ops(a: bool, b: bool) -> i32 {
    ((a && b) as i32) * 4 + ((a || b) as i32) * 2 + ((!a) as i32)
}

#[no_mangle]
pub extern "C" fn checked_add(a: i32, b: i32) -> i32 {
    a + b
}

#[no_mangle]
pub extern "C" fn nested() -> i32 {
    let mut total = 0;
    for i in 1..=10 {
        if i % 3 == 0 {
            continue;
        }
        if i > 7 {
            break;
        }
        total += i * i;
    }
    total
}

#[repr(C)]
pub struct Node {
    pub val: i32,
    pub next: *mut Node,
}

#[no_mangle]
pub extern "C" fn list_sum(head: *mut Node) -> i32 {
    let mut s = 0;
    let mut cur = head;
    while !cur.is_null() {
        s += unsafe { (*cur).val };
        cur = unsafe { (*cur).next };
    }
    s
}

#[no_mangle]
pub extern "C" fn result_like(x: i32) -> i32 {
    enum E {
        A(i32),
        B(i32),
    }
    let e = if x >= 0 { E::A(x) } else { E::B(-x) };
    match e {
        E::A(v) => v * 2,
        E::B(v) => v * 3,
    }
}

#[no_mangle]
pub extern "C" fn str_eq_glcc() -> i32 {
    let s = "glcc";
    (s.len() == 4 && s.as_bytes()[1] == b'l') as i32
}
