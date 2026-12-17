//! Runs a body on the host, each group in lockstep.

mod conv;
mod ops;

use crate::lockstep::{Slabs, bf16_pair, leaders, round_e4m3, round_f16, to_e2m1, to_e4m3, to_f16};
use ops::{
    Arg, Val, apply_bin, apply_scalar, field, load_many, read_bytes, sign_extend, store_one,
};
use std::collections::HashMap;
use tessera_codegen::form::Load;
use tessera_codegen::ir::{BinOp, Body, Expr, Helper, Intrinsic, Param, Stmt, Ty, gather};
use tessera_codegen::numerics::Precision;
use tessera_graph::{E2M1, E4M3, F16};

/// One argument of a launch, on the host side.
#[derive(Clone, Copy, Debug)]
pub enum ArgVal {
    /// Buffer `at` in the launch's list, `skip` elements in.
    Buf {
        at: usize,
        skip: usize,
        form: &'static dyn Load,
    },
    U32(u32),
    F32(f32),
}

impl ArgVal {
    /// A buffer is a pointer to its first element.
    fn val(self) -> Val {
        match self {
            ArgVal::Buf { at, skip, form } => Val::P(at, form.offset(skip)),
            ArgVal::U32(v) => Val::U(v),
            ArgVal::F32(v) => Val::F(v),
        }
    }
}

/// The launch's layout of thread groups.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub groups: usize,
    pub threads: usize,
}

/// One group's state while it runs.
struct Group<'a, 'b> {
    threads: usize,
    lanes: usize,
    precision: Precision,
    first: usize,
    /// Names in scope, innermost last, each a value per thread.
    vars: Vec<(&'b str, Vec<Val>)>,
    /// Recycled per-thread value buffers.
    pool: Vec<Vec<Val>>,
    /// Recycled per-thread mask buffers.
    masks: Vec<Vec<bool>>,
    /// Local arrays, by name, then thread, then element.
    arrays: HashMap<&'b str, Vec<Vec<Val>>>,
    shared: HashMap<&'b str, Vec<Val>>,
    /// Tile sums by name: rows, columns, each SIMD group's block.
    tiles: HashMap<&'b str, (usize, usize, Vec<Vec<f32>>)>,
    /// Threads that returned.
    done: Vec<bool>,
    any_done: bool,
    args: &'b [(&'b str, ArgVal)],
    buffers: &'b mut [&'a mut [u8]],
    /// The helpers a call may name.
    helpers: &'b [Helper],
}

impl<'a, 'b> Group<'a, 'b> {
    fn take_vals(&mut self, fill: Val) -> Vec<Val> {
        let mut v = self.pool.pop().unwrap_or_default();
        v.clear();
        v.resize(self.threads, fill);
        v
    }

    fn take_empty(&mut self) -> Vec<Val> {
        let mut v = self.pool.pop().unwrap_or_default();
        v.clear();
        v
    }

    fn recycle(&mut self, v: Vec<Val>) {
        self.pool.push(v);
    }

    fn take_mask(&mut self) -> Vec<bool> {
        let mut m = self.masks.pop().unwrap_or_default();
        m.clear();
        m.resize(self.threads, false);
        m
    }

    fn recycle_mask(&mut self, m: Vec<bool>) {
        self.masks.push(m);
    }

    fn pop_vars(&mut self, depth: usize) {
        while self.vars.len() > depth {
            if let Some((_, v)) = self.vars.pop() {
                self.pool.push(v);
            }
        }
    }

    fn find_arg(&self, name: &str) -> Option<ArgVal> {
        self.args.iter().find(|(n, _)| *n == name).map(|(_, a)| *a)
    }

    fn const_val(&self, e: &Expr) -> Option<Val> {
        match e {
            Expr::Int(x) => Some(Val::U(*x as u32)),
            Expr::Cast(Ty::U64, a) => match &**a {
                Expr::Int(x) => Some(Val::L(*x as u64)),
                _ => None,
            },
            Expr::Float(x) => Some(Val::F(*x as f32)),
            Expr::Bool(b) => Some(Val::B(*b)),
            Expr::Var(name) => self.find_arg(name).map(ArgVal::val),
            _ => None,
        }
    }

    fn lookup(&self, name: &str) -> &[Val] {
        self.vars
            .iter()
            .rev()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| v.as_slice())
            .unwrap_or_else(|| panic!("`{name}` is not in scope"))
    }

    fn lookup_mut(&mut self, name: &str) -> &mut Vec<Val> {
        self.vars
            .iter_mut()
            .rev()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| v)
            .unwrap_or_else(|| panic!("`{name}` is not in scope"))
    }

    fn arg(&self, name: &str) -> Arg {
        match self.find_arg(name) {
            Some(ArgVal::Buf { at, skip, form }) => Arg {
                buffer: at,
                skip,
                form,
            },
            _ => panic!("`{name}` is not a buffer"),
        }
    }

    /// Element `index` of a buffer, widened to the register type.
    fn load(&self, arg: &Arg, index: u64) -> Val {
        let bytes = &self.buffers[arg.buffer];
        let at = arg.skip + index as usize;
        if arg.form.bytes(at + 1) > bytes.len() {
            panic!("a read {index} elements past buffer {}", arg.buffer);
        }
        match arg.form.dtype().is_float() {
            true => Val::F(arg.form.unpack(bytes, at)),
            false => Val::U(arg.form.word(bytes, at)),
        }
    }

    /// Stores one element into a writable buffer form.
    fn store(&mut self, arg: &Arg, index: u64, value: Val) {
        store_one(arg, self.buffers, index, value);
    }

    /// Four consecutive elements as floats.
    fn load4(&self, arg: &Arg, index: u64) -> Val {
        let mut out = [0.0f32; 4];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.load(arg, index + i as u64).f();
        }
        Val::V(out)
    }

    /// `e` for every thread. `mask` says which values matter.
    fn eval(&mut self, e: &Expr, mask: &[bool]) -> Vec<Val> {
        let n = self.threads;
        match e {
            Expr::Int(x) => self.take_vals(Val::U(*x as u32)),
            Expr::Float(x) => self.take_vals(Val::F(*x as f32)),
            Expr::Bool(b) => self.take_vals(Val::B(*b)),
            Expr::Var(name) => match self.find_arg(name) {
                Some(arg) => self.take_vals(arg.val()),
                None => match self.pool.pop() {
                    Some(mut v) => {
                        v.clear();
                        v.extend_from_slice(self.lookup(name));
                        v
                    }
                    None => self.lookup(name).to_vec(),
                },
            },
            Expr::Neg(a) => {
                let mut v = self.eval(a, mask);
                for x in &mut v {
                    *x = match *x {
                        Val::F(f) => Val::F(-f),
                        Val::U(u) => Val::U(u.wrapping_neg()),
                        Val::L(l) => Val::L(l.wrapping_neg()),
                        other => other,
                    };
                }
                v
            }
            Expr::Not(a) => {
                let mut v = self.eval(a, mask);
                for x in &mut v {
                    *x = match *x {
                        Val::U(u) => Val::U(!u),
                        Val::L(l) => Val::L(!l),
                        other => Val::B(!other.b()),
                    };
                }
                v
            }
            Expr::Cast(Ty::U64, a) if matches!(&**a, Expr::Int(_)) => {
                let Expr::Int(x) = &**a else { unreachable!() };
                self.take_vals(Val::L(*x as u64))
            }
            Expr::Cast(ty, a) => {
                let mut v = self.eval(a, mask);
                for x in &mut v {
                    *x = match ty {
                        Ty::F32 => Val::F(x.f()),
                        Ty::U32 => Val::U(x.u()),
                        Ty::U64 => Val::L(x.l()),
                        Ty::Bool => Val::B(x.b()),
                        other => panic!("no cast to {other:?}"),
                    };
                }
                v
            }
            // The right side runs only where it decides the result.
            Expr::Bin(BinOp::And, a, b) => self.branch(a, b, &Expr::Bool(false), mask),
            Expr::Bin(BinOp::Or, a, b) => self.branch(a, &Expr::Bool(true), b, mask),
            Expr::Bin(op, a, b) => {
                let mut va = self.eval(a, mask);
                if let Some(rhs) = self.const_val(b) {
                    apply_scalar(*op, &mut va, rhs, mask);
                    return va;
                }
                if let Expr::Var(bname) = &**b {
                    let rhs = self.lookup(bname);
                    apply_bin(*op, &mut va, rhs, mask);
                    return va;
                }
                let vb = self.eval(b, mask);
                apply_bin(*op, &mut va, &vb, mask);
                self.recycle(vb);
                va
            }
            Expr::Index(base, at) => {
                let Expr::Var(name) = &**base else {
                    panic!("an index names what it reads");
                };
                if let Expr::Var(idx_name) = &**at
                    && self.find_arg(idx_name).is_none()
                    && let Some(ArgVal::Buf {
                        at: buffer,
                        skip,
                        form,
                    }) = self.find_arg(name)
                {
                    let arg = Arg { buffer, skip, form };
                    let mut out = self.take_empty();
                    load_many(&arg, self.buffers, self.lookup(idx_name), &mut out, mask);
                    return out;
                }
                let mut at = self.eval(at, mask);
                if let Some(ArgVal::Buf {
                    at: buffer,
                    skip,
                    form,
                }) = self.find_arg(name)
                {
                    let arg = Arg { buffer, skip, form };
                    let mut out = self.take_empty();
                    load_many(&arg, self.buffers, &at, &mut out, mask);
                    self.recycle(at);
                    out
                } else if let Some(shared) = self.shared.get(name.as_str()) {
                    for t in 0..n {
                        at[t] = if mask[t] {
                            shared[at[t].u() as usize]
                        } else {
                            Val::F(0.0)
                        };
                    }
                    at
                } else if let Some(arrays) = self.arrays.get(name.as_str()) {
                    for t in 0..n {
                        at[t] = if mask[t] {
                            arrays[t][at[t].u() as usize]
                        } else {
                            Val::F(0.0)
                        };
                    }
                    at
                } else {
                    let mut out = self.take_empty();
                    read_bytes(self.lookup(name), &at, &mut out, mask, 1, self.buffers);
                    self.recycle(at);
                    out
                }
            }
            Expr::Field(base, h) => {
                let mut v = self.eval(base, mask);
                let i = match h {
                    'x' => 0,
                    'y' => 1,
                    'z' => 2,
                    _ => 3,
                };
                for x in &mut v {
                    *x = Val::F(x.v()[i]);
                }
                v
            }
            Expr::Select(c, a, b) => self.branch(c, a, b, mask),
            Expr::Call(i, args) => self.call(*i, args, mask),
            Expr::Fn(name, _, args) => {
                let helpers = self.helpers;
                let Some(h) = helpers.iter().find(|h| h.name == *name) else {
                    panic!("`{name}` is not a helper of this body");
                };
                let args = args.iter().map(|a| self.eval(a, mask)).collect();
                self.enter(h, args, mask)
            }
        }
    }

    /// `if c { a } else { b }`, each side only where taken.
    fn branch(&mut self, c: &Expr, a: &Expr, b: &Expr, mask: &[bool]) -> Vec<Val> {
        let c = self.eval(c, mask);
        let n = mask.len();
        let mut yes = self.take_mask();
        let mut no = self.take_mask();
        let (mut any_yes, mut any_no) = (false, false);
        for t in 0..n {
            if mask[t] {
                if c[t].b() {
                    yes[t] = true;
                    any_yes = true;
                } else {
                    no[t] = true;
                    any_no = true;
                }
            }
        }
        if !any_no {
            self.recycle(c);
            self.recycle_mask(no);
            let out = self.eval(a, &yes);
            self.recycle_mask(yes);
            return out;
        }
        if !any_yes {
            self.recycle(c);
            self.recycle_mask(yes);
            let out = self.eval(b, &no);
            self.recycle_mask(no);
            return out;
        }
        let (mut va, vb) = (self.eval(a, &yes), self.eval(b, &no));
        for t in 0..n {
            if !c[t].b() {
                va[t] = vb[t];
            }
        }
        self.recycle(vb);
        self.recycle(c);
        self.recycle_mask(yes);
        self.recycle_mask(no);
        va
    }

    fn call(&mut self, i: Intrinsic, args: &[Expr], mask: &[bool]) -> Vec<Val> {
        host(i)(self, args, mask)
    }

    fn unary(&mut self, args: &[Expr], mask: &[bool], f: fn(f32) -> f32) -> Vec<Val> {
        let mut v = self.eval(&args[0], mask);
        for x in &mut v {
            *x = Val::F(f(x.f()));
        }
        v
    }

    fn pair(&mut self, args: &[Expr], mask: &[bool], f: fn(f32, f32) -> f32) -> Vec<Val> {
        let (mut a, b) = (self.eval(&args[0], mask), self.eval(&args[1], mask));
        for (x, &y) in a.iter_mut().zip(&b) {
            *x = Val::F(f(x.f(), y.f()));
        }
        self.recycle(b);
        a
    }

    /// The `bits` wide field at `args`, widened with `f`.
    fn narrow(&mut self, args: &[Expr], mask: &[bool], bits: u32, f: fn(u32) -> f32) -> Vec<Val> {
        let (mut w, l) = (self.eval(&args[0], mask), self.eval(&args[1], mask));
        for (x, &lo) in w.iter_mut().zip(&l) {
            *x = Val::F(f(field(x.u(), lo.u(), bits)));
        }
        self.recycle(l);
        w
    }

    /// `f` of each bit field and its width.
    fn fields(&mut self, args: &[Expr], mask: &[bool], f: fn(u32, u32) -> Val) -> Vec<Val> {
        let (mut w, l, n) = (
            self.eval(&args[0], mask),
            self.eval(&args[1], mask),
            self.eval(&args[2], mask),
        );
        for t in 0..n.len() {
            let width = n[t].u();
            w[t] = f(field(w[t].u(), l[t].u(), width), width);
        }
        self.recycle(l);
        self.recycle(n);
        w
    }

    /// The `width` bytes at a byte offset, as a u32.
    fn read(&mut self, args: &[Expr], mask: &[bool], width: usize) -> Vec<Val> {
        let (base, at) = (self.eval(&args[0], mask), self.eval(&args[1], mask));
        let mut out = self.take_empty();
        read_bytes(&base, &at, &mut out, mask, width, self.buffers);
        self.recycle(base);
        self.recycle(at);
        out
    }

    /// Helper `h` with `args` for its parameters, under `mask`.
    fn enter(&mut self, h: &'b Helper, args: Vec<Vec<Val>>, mask: &[bool]) -> Vec<Val> {
        // A helper sees its own names only.
        let named = std::mem::take(&mut self.args);
        let arrays = std::mem::take(&mut self.arrays);
        let shared = std::mem::take(&mut self.shared);
        let depth = self.vars.len();
        for (param, vals) in h.body.params.iter().zip(args) {
            self.vars.push((param.name(), vals));
        }
        // Its locals stay in scope for the value.
        for s in &h.body.stmts {
            self.stmt(s, mask);
        }
        let ret = h.body.ret.as_ref().expect("a helper has a value");
        let value = self.eval(ret, mask);
        self.pop_vars(depth);
        (self.args, self.arrays, self.shared) = (named, arrays, shared);
        value
    }

    /// Every thread's statements, under `mask`.
    fn block(&mut self, stmts: &'b [Stmt], mask: &[bool]) {
        if stmts.is_empty() || !mask.iter().any(|&m| m) {
            return;
        }
        let depth = self.vars.len();
        let mut live = Vec::new();
        for s in stmts {
            if !self.any_done {
                self.stmt(s, mask);
                continue;
            }
            live.clear();
            let mut any = false;
            for (&m, &d) in mask.iter().zip(&self.done) {
                let on = m && !d;
                any |= on;
                live.push(on);
            }
            if !any {
                break;
            }
            self.stmt(s, &live);
        }
        self.pop_vars(depth);
    }

    fn assign(&mut self, target: &Expr, value: Vec<Val>, mask: &[bool]) {
        match target {
            Expr::Var(name) => {
                let vals = self.lookup_mut(name);
                for (t, &v) in value.iter().enumerate() {
                    if mask[t] {
                        vals[t] = v;
                    }
                }
            }
            Expr::Index(base, at) => {
                let Expr::Var(name) = &**base else {
                    panic!("an index names what it writes");
                };
                let at = self.eval(at, mask);
                let n = self.threads;
                if let Some(ArgVal::Buf {
                    at: buffer,
                    skip,
                    form,
                }) = self.find_arg(name)
                {
                    let arg = Arg { buffer, skip, form };
                    for t in 0..n {
                        if mask[t] {
                            self.store(&arg, at[t].l(), value[t]);
                        }
                    }
                } else if let Some(shared) = self.shared.get_mut(name.as_str()) {
                    for t in 0..n {
                        if mask[t] {
                            shared[at[t].u() as usize] = value[t];
                        }
                    }
                } else {
                    let arrays = self.arrays.get_mut(name.as_str()).expect("a local array");
                    for t in 0..n {
                        if mask[t] {
                            arrays[t][at[t].u() as usize] = value[t];
                        }
                    }
                }
                self.recycle(at);
            }
            Expr::Field(base, h) => {
                let Expr::Var(name) = &**base else {
                    panic!("a field names its value");
                };
                let i = match h {
                    'x' => 0,
                    'y' => 1,
                    'z' => 2,
                    _ => 3,
                };
                let vals = self.lookup_mut(name);
                for (t, &v) in value.iter().enumerate() {
                    if mask[t] {
                        let mut four = vals[t].v();
                        four[i] = v.f();
                        vals[t] = Val::V(four);
                    }
                }
            }
            other => panic!("cannot assign to {other:?}"),
        }
        self.recycle(value);
    }

    /// A tile block's rows, columns and this lane's share.
    fn tile_shape(&self, acc: &str) -> (usize, usize, usize) {
        let (rows, cols, _) = &self.tiles[acc];
        (*rows, *cols, (rows * cols).div_ceil(self.lanes))
    }

    fn stmt(&mut self, s: &'b Stmt, mask: &[bool]) {
        let n = self.threads;
        match s {
            Stmt::Let { name, init } => {
                let v = self.eval(init, mask);
                self.vars.push((name.as_str(), v));
            }
            Stmt::Array { name, ty, len } => {
                let zero = if *ty == Ty::F32 {
                    Val::F(0.0)
                } else {
                    Val::U(0)
                };
                self.arrays.insert(name.as_str(), vec![vec![zero; *len]; n]);
            }
            Stmt::Shared { name, ty, len } => {
                let zero = if *ty == Ty::F32 {
                    Val::F(0.0)
                } else {
                    Val::U(0)
                };
                self.shared.insert(name.as_str(), vec![zero; *len]);
            }
            Stmt::AtomicShared { name, len } => {
                self.shared.insert(name.as_str(), vec![Val::U(0); *len]);
            }
            Stmt::AtomicAdd { name, at, value } => {
                let (at, value) = (self.eval(at, mask), self.eval(value, mask));
                let shared = self.shared.get_mut(name.as_str()).expect("atomic shared");
                for t in 0..n {
                    if mask[t] {
                        let idx = at[t].u() as usize;
                        shared[idx] = Val::U(shared[idx].u().wrapping_add(value[t].u()));
                    }
                }
                self.recycle(at);
                self.recycle(value);
            }
            Stmt::Assign {
                target,
                op,
                value: Expr::Call(Intrinsic::Sum32, args),
            } => {
                assert!(op.is_none(), "`v = sum32(v)`");
                let v = self.call(Intrinsic::Sum32, args, mask);
                self.assign(target, v, mask);
            }
            Stmt::Assign { target, op, value } => {
                if let (Some(op), Expr::Var(name)) = (*op, target)
                    && let Some(rhs) = self.const_val(value)
                {
                    let vals = self.lookup_mut(name);
                    apply_scalar(op, vals, rhs, mask);
                    return;
                }
                let mut v = self.eval(value, mask);
                if let (Some(op), Expr::Var(name)) = (*op, target) {
                    let vals = self.lookup_mut(name);
                    apply_bin(op, vals, &v, mask);
                    self.recycle(v);
                    return;
                }
                if let Some(op) = op {
                    let mut old = self.eval(target, mask);
                    apply_bin(*op, &mut old, &v, mask);
                    self.recycle(v);
                    v = old;
                }
                self.assign(target, v, mask);
            }
            Stmt::For {
                var,
                from,
                to,
                step,
                body,
                ..
            } => {
                let (from, to, step) = (
                    self.eval(from, mask),
                    self.eval(to, mask),
                    self.eval(step, mask),
                );
                let slot = self.vars.len();
                self.vars.push((var.as_str(), from));
                let mut live = self.take_mask();
                loop {
                    let mut any = false;
                    {
                        let at = &self.vars[slot].1;
                        for t in 0..n {
                            let on = mask[t] && !self.done[t] && at[t].u() < to[t].u();
                            live[t] = on;
                            any |= on;
                        }
                    }
                    if !any {
                        break;
                    }
                    self.block(body, &live);
                    let vals = &mut self.vars[slot].1;
                    for t in 0..n {
                        if live[t] {
                            vals[t] = Val::U(vals[t].u().wrapping_add(step[t].u()));
                        }
                    }
                }
                self.recycle_mask(live);
                self.pop_vars(slot);
                self.recycle(to);
                self.recycle(step);
            }
            Stmt::If { cond, then, els } => {
                let c = self.eval(cond, mask);
                let mut yes = self.take_mask();
                let mut any_yes = false;
                let mut any_no = false;
                for t in 0..n {
                    if mask[t] {
                        if c[t].b() {
                            yes[t] = true;
                            any_yes = true;
                        } else {
                            any_no = true;
                        }
                    }
                }
                if any_yes && !then.is_empty() {
                    self.block(then, &yes);
                }
                if any_no && !els.is_empty() {
                    for t in 0..n {
                        yes[t] = mask[t] && !c[t].b();
                    }
                    self.block(els, &yes);
                }
                self.recycle_mask(yes);
                self.recycle(c);
            }
            Stmt::Return => {
                for (done, &on) in self.done.iter_mut().zip(mask) {
                    if on {
                        *done = true;
                        self.any_done = true;
                    }
                }
            }
            // Lockstep leaves every thread at the barrier already.
            Stmt::Barrier => {}
            Stmt::Expr(e) => {
                let v = self.eval(e, mask);
                self.recycle(v);
            }
            Stmt::TileAcc { name, rows, cols } => {
                let simds = n.div_ceil(self.lanes);
                let blocks = vec![vec![0.0f32; rows * cols]; simds];
                self.tiles.insert(name.as_str(), (*rows, *cols, blocks));
            }
            Stmt::TileHeld { name, rows, depth } => {
                let simds = n.div_ceil(self.lanes);
                let slabs = vec![vec![0.0f32; rows * depth]; simds];
                self.tiles.insert(name.as_str(), (*rows, *depth, slabs));
            }
            Stmt::TileHold {
                held,
                a,
                a_at,
                stride,
            } => {
                let Expr::Var(a) = a else {
                    panic!("a slab holds group memory by name");
                };
                let (a_at, stride) = (self.eval(a_at, mask), self.eval(stride, mask));
                let (rows, depth, _) = self.tiles[held.as_str()];
                for (s, t) in leaders(self.lanes, n, mask) {
                    let (at, stride) = (a_at[t].u() as usize, stride[t].u() as usize);
                    let from: Vec<f32> = (0..rows * depth)
                        .map(|i| self.shared[a.as_str()][at + i / depth * stride + i % depth].f())
                        .collect();
                    self.tiles.get_mut(held.as_str()).expect("held slab").2[s] = from;
                }
                self.recycle(a_at);
                self.recycle(stride);
            }
            Stmt::TileZero { acc } => {
                for block in &mut self.tiles.get_mut(acc.as_str()).expect("tile sums").2 {
                    block.fill(0.0);
                }
            }
            Stmt::TileScale { acc, by } => {
                let (rows, cols, per) = self.tile_shape(acc);
                for e in 0..per {
                    let mut r = self.take_vals(Val::U(0));
                    for (t, slot) in r.iter_mut().enumerate() {
                        *slot = Val::U(((t % self.lanes + e * self.lanes) / cols) as u32);
                    }
                    let slot = self.vars.len();
                    self.vars.push(("r", r));
                    let by = self.eval(by, mask);
                    self.pop_vars(slot);
                    let blocks = &mut self.tiles.get_mut(acc.as_str()).expect("tile sums").2;
                    for t in 0..n {
                        if mask[t] {
                            let at = t % self.lanes + e * self.lanes;
                            if at < rows * cols {
                                blocks[t / self.lanes][at] *= by[t].f();
                            }
                        }
                    }
                    self.recycle(by);
                }
            }
            Stmt::TileBlock {
                acc,
                a,
                a_at,
                b,
                b_at,
                stride,
                depth,
                parts,
                apart,
            } => {
                let (rows, cols, _) = self.tile_shape(acc);
                let (Expr::Var(a), Expr::Var(b)) = (a, b) else {
                    panic!("tiles multiply group memory by name");
                };
                let (a_at, b_at, stride, apart) = (
                    self.eval(a_at, mask),
                    self.eval(b_at, mask),
                    self.eval(stride, mask),
                    self.eval(apart, mask),
                );
                for (s, t) in leaders(self.lanes, n, mask) {
                    let at = Slabs {
                        a: a_at[t].u() as usize,
                        b: b_at[t].u() as usize,
                        stride: stride[t].u() as usize,
                        parts: *parts,
                        apart: apart[t].u() as usize,
                    };
                    let mut block = std::mem::take(
                        &mut self.tiles.get_mut(acc.as_str()).expect("tile sums").2[s],
                    );
                    let sb = &self.shared[b.as_str()];
                    let rb = |i: usize| sb[i].bits();
                    match self.tiles.get(a.as_str()) {
                        // A held slab: row `i / stride`, column `i % stride`.
                        Some((_, held, slabs)) => {
                            let (slab, at) = (&slabs[s], Slabs { a: 0, ..at });
                            let ra =
                                |i: usize| slab[i / at.stride * held + i % at.stride].to_bits();
                            at.products(self.precision, rows, cols, *depth, ra, rb, &mut block);
                        }
                        None => {
                            let sa = &self.shared[a.as_str()];
                            let ra = |i: usize| sa[i].bits();
                            at.products(self.precision, rows, cols, *depth, ra, rb, &mut block);
                        }
                    }
                    self.tiles.get_mut(acc.as_str()).expect("tile sums").2[s] = block;
                }
                self.recycle(a_at);
                self.recycle(b_at);
                self.recycle(stride);
                self.recycle(apart);
            }
            Stmt::TileEach { acc, body } => {
                let (rows, cols, per) = self.tile_shape(acc);
                let mut live = self.take_mask();
                for e in 0..per {
                    let mut r = self.take_vals(Val::U(0));
                    let mut c = self.take_vals(Val::U(0));
                    let mut v = self.take_vals(Val::F(0.0));
                    let blocks = &self.tiles[acc.as_str()].2;
                    for (t, &m) in mask.iter().enumerate() {
                        let at = t % self.lanes + e * self.lanes;
                        let on = m && at < rows * cols;
                        live[t] = on;
                        r[t] = Val::U((at / cols) as u32);
                        c[t] = Val::U((at % cols) as u32);
                        v[t] = Val::F(if on { blocks[t / self.lanes][at] } else { 0.0 });
                    }
                    let slot = self.vars.len();
                    self.vars.push(("r", r));
                    self.vars.push(("c", c));
                    self.vars.push(("v", v));
                    self.block(body, &live);
                    self.pop_vars(slot);
                }
                self.recycle_mask(live);
            }
        }
    }
}

type Host = for<'a, 'b> fn(&mut Group<'a, 'b>, &[Expr], &[bool]) -> Vec<Val>;

/// Runs each intrinsic per thread, from the table.
macro_rules! hosts {
    ($($(#[$doc:meta])* $var:ident = $kind:ident $($name:ident)::+ ($($arg:tt)*) $(-> $ret:ident)?
        { device: $dev:expr, text: $text:expr, wgsl: $wgsl:expr, host: $host:expr, count: $count:expr $(,)? })*) => {
        fn host(i: Intrinsic) -> Host {
            match i {
                $(Intrinsic::$var => $host,)*
            }
        }
    };
}

crate::intrinsic::table!(hosts);

/// Runs `body` over `grid`. `args` follow the parameters.
pub fn run(
    body: &Body,
    args: &[ArgVal],
    buffers: &mut [&mut [u8]],
    grid: Grid,
    lanes: usize,
    precision: Precision,
) {
    assert_eq!(args.len(), body.params.len(), "one argument per parameter");
    match body.entry.as_str() {
        "cpu_trellis_a8" => return crate::trellis_a8::exec_run(args, buffers),
        "cpu_hadamard" => return crate::hadamard::exec_hadamard(args, buffers),
        "cpu_rms_norm" => return crate::norm_rope::exec_rms(args, buffers),
        "cpu_add_rms_norm" => return crate::norm_rope::exec_add_rms(args, buffers),
        "cpu_rope" => return crate::norm_rope::exec_rope(args, buffers),
        "cpu_attend_tiled" => return crate::attend_tiled::exec_attend_tiled(args, buffers),
        "cpu_gated_act" => return crate::gated_act::exec_gated_act(args, buffers),
        "cpu_elemwise" => return crate::elemwise::exec_elemwise(args, buffers),
        _ => {}
    }
    let mut named = Vec::with_capacity(body.params.len());
    let mut helpers = Vec::new();
    for (param, arg) in body.params.iter().zip(args) {
        if let Param::Buffer { form, .. } = param {
            gather(&form.header(), &mut helpers);
        }
        named.push((param.name(), *arg));
    }
    gather(&body.helpers, &mut helpers);
    let mask = vec![true; grid.threads];
    let mut group = Group::new(grid.threads, lanes, precision, &named, buffers, &helpers);
    for g in 0..grid.groups {
        group.reset(g * grid.threads);
        group.block(&body.stmts, &mask);
    }
}

/// Helper `h` on one thread, with its callees from `gather`.
pub fn call(
    h: &Helper,
    helpers: &[Helper],
    args: &[ArgVal],
    buffers: &mut [&mut [u8]],
) -> Vec<f32> {
    assert_eq!(
        args.len(),
        h.body.params.len(),
        "one argument per parameter"
    );
    let mut group = Group::new(1, 1, Precision::EXACT, &[], buffers, helpers);
    let vals = args.iter().map(|a| vec![a.val()]).collect();
    match group.enter(h, vals, &[true])[0] {
        Val::V(four) => four.to_vec(),
        one => vec![one.f()],
    }
}

impl<'a, 'b> Group<'a, 'b> {
    fn new(
        threads: usize,
        lanes: usize,
        precision: Precision,
        args: &'b [(&'b str, ArgVal)],
        buffers: &'b mut [&'a mut [u8]],
        helpers: &'b [Helper],
    ) -> Self {
        Group {
            threads,
            lanes,
            precision,
            first: 0,
            vars: Vec::new(),
            pool: Vec::new(),
            masks: Vec::new(),
            arrays: HashMap::new(),
            shared: HashMap::new(),
            tiles: HashMap::new(),
            done: vec![false; threads],
            any_done: false,
            args,
            buffers,
            helpers,
        }
    }

    fn reset(&mut self, first: usize) {
        self.first = first;
        self.pop_vars(0);
        self.arrays.clear();
        self.shared.clear();
        self.tiles.clear();
        if self.any_done {
            self.done.fill(false);
            self.any_done = false;
        }
    }
}
