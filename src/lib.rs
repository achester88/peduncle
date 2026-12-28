use rand::random;
pub mod peduncle;
use peduncle::value::*;

pub struct Neuron {
    weight: f32,
}

impl Neuron {
    pub fn new(w: f32) -> Self {
        Neuron { weight: w }
    }

    pub fn eval(&self, input: f32) -> f32 {
        input * self.weight
    }
}

pub struct Layer {
    neurons: Vec<Neuron>,
    weights: Vec<f32>,
    bias: i32,
}

impl Layer {
    pub fn new(size: usize, weights: Option<Vec<f32>>, bias: Option<i32>) -> Self {
        //let mut rng = rand::rng();

        let new_bias = match bias {
            Some(x) => x,
            None => random(),
        };

        let new_weights = match weights {
            Some(x) => x,
            None => (0..size).map(|_| random()).collect(),
        };

        let mut new_neurons = Vec::with_capacity(size);

        for i in 0..new_weights.len() {
            new_neurons[i] = Neuron::new(new_weights[i]);
        }

        Layer {
            weights: new_weights,
            neurons: new_neurons,
            bias: new_bias,
        }
    }
}
