use crate::peduncle::value::{self, Value};
use rand::distr::{Distribution, Uniform};
use rand::random;

#[derive(Clone)]
pub struct Neuron {
    weight: Vec<Value>,
    bias: Value,
}

impl Neuron {
    pub fn new(nin: usize) -> Self {
        let mut rng = rand::rng();
        let dist = Uniform::new_inclusive(-1.0, 1.0).unwrap();

        let mut weight: Vec<Value> = vec![];
        let weights: Vec<f64> = dist.sample_iter(&mut rng).take(nin).collect();
        for w in weights {
            weight.push(Value::new_data(w));
        }
        let bias = Value::new_data(dist.sample(&mut rng));
        Neuron { weight, bias }
    }

    pub fn call(&self, input: Vec<Value>) -> Value {
        let mut act = Value::new_data(0.0);

        for i in 0..input.len() {
            act = act + (input[i].clone() * self.weight[i].clone());
        }

        (act + self.bias.clone()).tanh()
    }

    pub fn parameters(&self) -> Vec<Value> {
        let mut out = self.weight.clone();
        out.push(self.bias.clone());
        out
    }
}
