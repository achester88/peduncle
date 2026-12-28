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

#[test]
fn a2a2() {
    let a = Value::new_data(2.0);
    let result = a.clone() + a.clone();
    println!("{:?}", result);
    result.backward();
    assert_eq!(result.data(), 4.0);
    assert_eq!(result.grad(), 1.0);
    assert_eq!(a.grad(), 2.0);
}

#[test]
fn add_and_mut() {
    let a = Value::new_data(2.0);
    let b = Value::new_data(4.0);
    let c = Value::new_data(5.0);
    let result = (a.clone() * c.clone()) + b.clone();
    println!("{:?}", result);
    result.backward();
    assert_eq!(result.data(), 14.0);
    assert_eq!(result.grad(), 1.0);
    assert_eq!(a.grad(), 5.0);
    assert_eq!(b.grad(), 1.0);
    assert_eq!(c.grad(), 2.0);
}

#[test]
fn div() {
    let a = Value::new_data(12.0);
    let b = Value::new_data(4.0);
    let result = a.clone() / b.clone();
    println!("{:?}", result);
    result.backward();
    assert_eq!(result.data(), 3.0);
    assert_eq!(a.grad(), 0.25);
    assert_eq!(b.grad(), -0.75);
}
