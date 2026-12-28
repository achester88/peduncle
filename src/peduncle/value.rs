use std::cell::RefCell;
use std::ops::Add;
use std::rc::Rc;
use std::result;

#[derive(Debug, PartialEq)]
pub enum OP {
    NONE,
    ADD,
    SUB,
    MUL,
    NEG,
    POW,
    DIV,
    EXP,
    TANH,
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

    pub fn data(&self) -> f64 {
        self.0.borrow().data
    }

    pub fn grad(&self) -> f64 {
        self.0.borrow().grad
    }

    pub fn backward(&self) {
        let topo: Vec<Value> = build_topo(self.clone());

        self.0.borrow_mut().grad = 1.0;

        let out = self.0.borrow();

        for node in topo.iter().rev() {
            match out.op {
                OP::ADD => {
                    out.prev[0].0.borrow_mut().grad += 1.0 * out.grad;
                    out.prev[1].0.borrow_mut().grad += 1.0 * out.grad;
                }
                _ => {
                    todo!()
                }
            }
        }
    }
}

fn build_topo(v: Value) -> Vec<Value> {
    let mut topo: Vec<Value> = vec![];
    let mut visited = vec![];

    if !visited.contains(&v) {
        visited.push(v.clone());
        for child in &v.clone().0.borrow().prev {
            topo.extend(build_topo(child.clone()));
        }
        topo.push(v.clone());
    }

    topo
}

impl Add for Value {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Value::new(
            self.0.borrow().data + self.0.borrow().data,
            vec![self.clone(), rhs.clone()],
            OP::ADD,
            None,
        )
    }
}
