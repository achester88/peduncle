use peduncle::peduncle::value::*;

#[test]
fn a2b2() {
    let a = Value::new_data(2.0);
    let b = Value::new_data(2.0);
    let result = a + b;
    println!("{:?}", result);
    assert_eq!(result.data(), 4.0);
    assert_eq!(result.grad(), 0.0);
    result.backward();
    assert_eq!(result.grad(), 1.0);
}
