use rand::random;
pub mod peduncle;
use peduncle::nn::{MLP, Neuron};
use peduncle::value::*;

#[test]
fn test_mlp() {
    println!("hi");
    let xs: Vec<Vec<Value>> = vec![
        Value::from_vec(vec![2.0, 3.0, -1.0]),
        Value::from_vec(vec![3.0, -1.0, 0.5]),
        Value::from_vec(vec![0.5, 1.0, 1.0]),
        Value::from_vec(vec![1.0, 1.0, -1.0]),
    ];

    let ys: Vec<Value> = Value::from_vec(vec![1.0, -1.0, -1.0, 1.0]);

    let n = MLP::new(3, vec![4, 4, 1]);
    for x in xs {
        let guess = n.call(x.clone());
        println!("{:?} -> {:?}", x, guess[0].data());
    }
    assert_eq!(1, 0);
}
