use crate::peduncle::nn::neuron::Neuron;
use crate::peduncle::value::{self, Value};
use rand::distr::{Distribution, Uniform};
use rand::random;

#[derive(Clone)]
pub struct Layer {
    neurons: Vec<Neuron>,
    bias: Value,
}

impl Layer {
    pub fn new(nin: usize, nout: usize) -> Self {
        let mut rng = rand::rng();
        let dist = Uniform::new_inclusive(-1.0, 1.0).unwrap();

        let mut neurons: Vec<Neuron> = vec![];
        for _ in 0..nout {
            neurons.push(Neuron::new(nin));
        }
        let bias = Value::new_data(dist.sample(&mut rng));
        Layer { neurons, bias }
    }

    pub fn call(&self, input: Vec<Value>) -> Vec<Value> {
        let mut out: Vec<Value> = vec![];
        for i in 0..self.neurons.len() {
            out.push(self.neurons[i].call(input.clone()))
        }

        out
    }

    pub fn parameters(&self) -> Vec<Value> {
        let mut out = vec![];
        for n in &self.neurons {
            out.extend(n.parameters());
        }
        out
    }
}
