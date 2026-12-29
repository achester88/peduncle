use crate::peduncle::nn::layer::Layer;
use crate::peduncle::value::{self, Value};
use rand::distr::{Distribution, Uniform};
use rand::random;

pub struct MLP {
    layers: Vec<Layer>,
}

impl MLP {
    pub fn new(nin: usize, nouts: Vec<usize>) -> Self {
        let mut sz: Vec<usize> = vec![nin];
        sz.extend(nouts.clone());

        let mut layers: Vec<Layer> = vec![];
        for i in 0..nouts.len() {
            layers.push(Layer::new(sz[i], sz[i + 1]))
        }
        MLP { layers }
    }

    pub fn call(&self, input: Vec<Value>) -> Vec<Value> {
        let mut out: Vec<Value> = input;
        for layer in self.layers.clone() {
            out = layer.call(out);
        }

        out
    }

    pub fn parameters(&self) -> Vec<Value> {
        let mut out = vec![];
        for layer in self.layers.clone() {
            out.extend(layer.parameters());
        }
        out
    }
}
