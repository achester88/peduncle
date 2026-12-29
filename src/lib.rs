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

    let mut ypred: Vec<Value> = vec![];
    for t in 0..100 {
        ypred = vec![];

        for x in &xs {
            let guess = n.call(x.clone());
            // println!("{:?} -> {:?}", x, guess[0].data());
            ypred.push(guess[0].clone());
        }

        let mut loss = Value::new_data(0.0);
        for i in 0..ypred.len() {
            loss = loss + (ypred[i].clone() - ys[i].clone()).pow(2.0);
        }

        loss.backward();

        for mut p in n.parameters() {
            p.update_data(p.data() + (-0.05 * p.grad()))
        }

        println!("t: {}, loss: {}", t, loss.data())
    }

    let mut ypreddata = vec![];
    for v in ypred {
        ypreddata.push(v.data());
    }
    println!("ypred: {:?}", ypreddata);

    assert_eq!(1, 0);
}
