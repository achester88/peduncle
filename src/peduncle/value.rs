use std::cell::RefCell;
use std::collections::HashSet;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::rc::Rc;

use crate::peduncle::value::OP::TANH;

#[derive(Debug, PartialEq)]
pub enum OP {
    NONE,
    ADD,
    MUL,
    POW(f64),
    EXP,
    TANH,
    RELU,
}

#[derive(Debug, PartialEq)]
pub struct ValueData {
    pub data: f64,
    pub grad: f64,
    pub prev: Vec<Value>,
    pub op: OP,
    pub label: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Value(Rc<RefCell<ValueData>>);

impl Value {
    pub fn new(data: f64, children: Vec<Value>, op: OP, label: Option<String>) -> Self {
        Self(Rc::new(RefCell::new(ValueData {
            data,
            grad: 0.0,
            prev: children,
            op,
            label,
        })))
    }

    pub fn new_data(data: f64) -> Self {
        Value::new(data, vec![], OP::NONE, None)
    }

    pub fn new_dl(data: f64, label: String) -> Self {
        Value::new(data, vec![], OP::NONE, Some(label))
    }

    pub fn from_vec(data: Vec<f64>) -> Vec<Value> {
        let mut out = vec![];
        for x in data {
            out.push(Value::new_data(x));
        }
        out
    }

    pub fn data(&self) -> f64 {
        self.0.borrow().data
    }

    pub fn update_data(&mut self, val: f64) {
        self.0.borrow_mut().data = val;
    }

    pub fn grad(&self) -> f64 {
        self.0.borrow().grad
    }

    pub fn backward(&self) {
        let topo: Vec<Value> = build_topo(self.clone());

        for node in &topo {
            node.0.borrow_mut().grad = 0.0;
        }

        self.0.borrow_mut().grad = 1.0;

        for node in topo.iter().rev() {
            let out = node.0.borrow();

            match out.op {
                OP::ADD => {
                    out.prev[0].0.borrow_mut().grad += 1.0 * out.grad;
                    out.prev[1].0.borrow_mut().grad += 1.0 * out.grad;
                }
                OP::MUL => {
                    let sdata = out.prev[0].data();
                    let odata = out.prev[1].data();

                    out.prev[0].0.borrow_mut().grad += odata * out.grad;
                    out.prev[1].0.borrow_mut().grad += sdata * out.grad;
                }
                OP::POW(deg) => {
                    if deg != 0.0 {
                        let mut selfv = out.prev[0].0.borrow_mut();

                        selfv.grad += deg * (selfv.data.powf(deg - 1.0)) * out.grad
                    }
                }
                OP::EXP => {
                    let mut selfv = out.prev[0].0.borrow_mut();

                    selfv.grad += out.data * out.grad
                }
                OP::TANH => {
                    let mut selfv = out.prev[0].0.borrow_mut();

                    selfv.grad += (1.0 - out.data.powi(2)) * out.grad;
                }
                OP::RELU => {
                    let mut selfv = out.prev[0].0.borrow_mut();

                    if out.data > 0.0 {
                        selfv.grad += out.grad;
                    }
                }
                OP::NONE => {}
            }
        }
    }

    pub fn pow(self, deg: f64) -> Value {
        Value::new(self.data().powf(deg), vec![self], OP::POW(deg), None)
    }

    pub fn exp(self) -> Value {
        Value::new(f64::exp(self.data()), vec![self], OP::EXP, None)
    }

    pub fn tanh(self) -> Value {
        Value::new(self.data().tanh(), vec![self], OP::TANH, None)
    }

    pub fn reLU(self) -> Value {
        Value::new(self.data().max(0.0), vec![self], OP::RELU, None)
    }
}

fn build_topo(v: Value) -> Vec<Value> {
    let mut topo: Vec<Value> = vec![];
    let mut visited = HashSet::new();

    fn visit(v: &Value, topo: &mut Vec<Value>, visited: &mut HashSet<*const RefCell<ValueData>>) {
        if !visited.insert(Rc::as_ptr(&v.0)) {
            return;
        }

        for child in &v.0.borrow().prev {
            visit(child, topo, visited);
        }
        topo.push(v.clone());
    }

    visit(&v, &mut topo, &mut visited);

    topo
}

impl Add for Value {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Value::new(self.data() + rhs.data(), vec![self, rhs], OP::ADD, None)
    }
}

impl Mul for Value {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Value::new(self.data() * rhs.data(), vec![self, rhs], OP::MUL, None)
    }
}

impl Neg for Value {
    type Output = Self;

    fn neg(self) -> Self::Output {
        self * Value::new_data(-1.0)
    }
}

impl Sub for Value {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        self + (-rhs)
    }
}

impl Div for Value {
    type Output = Self;

    fn div(self, rhs: Self) -> Self::Output {
        self * (rhs.pow(-1.0))
    }
}
