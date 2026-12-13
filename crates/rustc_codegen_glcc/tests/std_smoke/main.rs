use std::collections::HashMap;
use std::io::Write;

trait Shape {
    fn area(&self) -> f64;
    fn name(&self) -> &str;
    fn describe(&self) -> String { format!("{}:{}", self.name(), self.area() as i32) }
}
struct Circle(f64);
struct Square(f64);
impl Shape for Circle {
    fn area(&self) -> f64 { std::f64::consts::PI * self.0 * self.0 }
    fn name(&self) -> &str { "circle" }
}
impl Shape for Square {
    fn area(&self) -> f64 { self.0 * self.0 }
    fn name(&self) -> &str { "square" }
}

fn check(cond: bool, fails: &mut i32, tag: &str) {
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(tag.as_bytes());
    let _ = out.write_all(b"\n");
    if !cond { *fails += 1; }
}

fn main() -> std::process::ExitCode {
    let mut fails = 0;
    let shapes: Vec<Box<dyn Shape>> = vec![Box::new(Circle(2.0)), Box::new(Square(3.0))];
    check((shapes[0].area() - 12.566370614359172).abs() < 1e-9, &mut fails, "dyn circle area");
    check((shapes[1].area() - 9.0).abs() < 1e-9, &mut fails, "dyn square area");
    check(shapes[0].name() == "circle", &mut fails, "dyn name");
    check(shapes[0].describe() == "circle:12", &mut fails, "dyn default method");
    check(shapes[1].describe() == "square:9", &mut fails, "dyn default method 2");

    let mut acc = 10;
    let mut add = |x: i32| { acc += x; acc };
    check(add(5) == 15 && add(1) == 16, &mut fails, "closure capture mut");

    let v: Vec<i32> = (1..=10).filter(|x| x % 2 == 0).map(|x| x * x).collect();
    check(v == vec![4, 16, 36, 64, 100], &mut fails, "vec iterators");

    let mut m: HashMap<String, i32> = HashMap::new();
    m.insert("a".to_string(), 1);
    m.insert("b".to_string(), 2);
    check(m.get("a") == Some(&1) && m.len() == 2, &mut fails, "hashmap");

    let opt: Option<i32> = Some(40).and_then(|x| if x > 0 { Some(x + 2) } else { None });
    check(opt == Some(42), &mut fails, "option and_then");

    let r: Result<i32, &str> = Err("x").or(Ok(42));
    check(r == Ok(42), &mut fails, "result or");

    let boxed: Box<dyn Iterator<Item = i32>> = Box::new(vec![1, 2, 3].into_iter());
    check(boxed.count() == 3, &mut fails, "dyn iterator");

    let mut s = String::from("hello");
    s.push_str(" glcc");
    check(s == "hello glcc" && s.len() == 10, &mut fails, "string");

    std::io::stdout().write_all(b"done\n").unwrap();
    std::process::ExitCode::from(fails as u8)
}
