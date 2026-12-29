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

#[test]
fn multiply_self() {
    let a = Value::new_data(3.0);
    let result = a.clone() * a.clone();

    result.backward();

    assert_eq!(result.data(), 9.0);
    assert_eq!(result.grad(), 1.0);
    assert_eq!(a.grad(), 6.0);
}

#[test]
fn sub() {
    let a = Value::new_data(3.0);
    let result = a.clone() - a.clone();

    result.backward();

    assert_eq!(result.data(), 0.0);
    assert_eq!(a.grad(), 0.0);
}

#[test]
fn div_self() {
    let a = Value::new_data(3.0);
    let result = a.clone() / a.clone();

    result.backward();

    assert_eq!(result.data(), 1.0);
    assert_eq!(a.grad(), 0.0);
}

#[test]
fn neg() {
    let a = Value::new_data(3.0);
    let result = -a.clone();

    result.backward();

    assert_eq!(result.data(), -3.0);
    assert_eq!(a.grad(), -1.0);
}

#[test]
fn cubed() {
    let a = Value::new_data(2.0);
    let result = a.clone().pow(3.0);

    result.backward();

    assert_eq!(result.data(), 8.0);
    assert_eq!(a.grad(), 12.0);
}

#[test]
fn inverse() {
    let a = Value::new_data(2.0);
    let result = a.clone().pow(-1.0);

    result.backward();

    assert_eq!(result.data(), 0.5);
    assert_eq!(a.grad(), -0.25);
}

#[test]
fn to_zeroth() {
    let a = Value::new_data(0.0);
    let result = a.clone().pow(0.0);

    result.backward();

    assert_eq!(result.data(), 1.0);
    assert_eq!(a.grad(), 0.0);
}

#[test]
fn e_x() {
    let a = Value::new_data(1.0);
    let result = a.clone().exp();

    result.backward();

    assert_eq!(result.data(), std::f64::consts::E);
    assert_eq!(a.grad(), std::f64::consts::E);
}

#[test]
fn tanh1() {
    let a = Value::new_data(1.0);
    let result = a.clone().tanh();

    result.backward();

    assert_eq!(result.data(), 0.7615941559557649);
    assert_eq!(a.grad(), 0.41997434161402614);
}

#[test]
fn tanh400() {
    let a = Value::new_data(400.0);
    let result = a.clone().tanh();

    result.backward();

    assert_eq!(result.data(), 1.0);
    assert_eq!(a.grad(), 0.0);
}

#[test]
fn relu_neg_2() {
    let a = Value::new_data(-2.0);
    let result = a.clone().reLU();

    result.backward();

    assert_eq!(result.data(), 0.0);
    assert_eq!(a.grad(), 0.0);
}

#[test]
fn relu_2() {
    let a = Value::new_data(2.0);
    let result = a.clone().reLU();

    result.backward();

    assert_eq!(result.data(), 2.0);
    assert_eq!(a.grad(), 1.0);
}
