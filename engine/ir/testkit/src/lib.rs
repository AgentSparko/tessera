//! Helpers that tests in every crate share.

mod attend;
mod attn_res;
mod compare;
mod epi;
mod fill;
mod gate;
mod gate_blend;
mod gate_down;
mod hc_mix;
mod hc_post;
mod hyper;
mod matmul;
mod matvec;
mod mix;
mod mixers;
mod narrow;
mod net;
mod noise;
mod norm_gate;
mod picked;
mod route;
mod scratch;
mod shared_mlp;
pub mod tools;

pub use compare::{argmax, cosine_f32, max_abs_diff};
pub use fill::{
    Placed, delta_inputs, fill, fill_port, unit_keys, weights, weights_with, x_pair, x_pair_of,
};
pub mod graphs;
pub use net::{HttpReply, TCP_TIMEOUT, http_serve, tcp_bind, tcp_connect, tcp_pair, tcp_timeouts};
pub use noise::Noise;
pub use scratch::{Scratch, scratch, stage};
pub use tools::{reference, references, run, toolkit};

fn replace_rows(expr: &mut tessera_graph::DimExpr, local: u64) {
    match expr {
        tessera_graph::DimExpr::Dim(tessera_graph::DimName::Rows) => {
            *expr = tessera_graph::DimExpr::Const(local);
        }
        tessera_graph::DimExpr::Mul(a, b) | tessera_graph::DimExpr::Add(a, b) => {
            replace_rows(a, local);
            replace_rows(b, local);
        }
        _ => {}
    }
}

/// Replaces `Rows` in shapes while keeping bounded `Rows`.
pub fn freeze_local_rows(mut g: tessera_graph::Graph, local: u64) -> tessera_graph::Graph {
    for n in &mut g.nodes {
        n.ty.shape.0.iter_mut().for_each(|e| replace_rows(e, local));
        match &mut n.op {
            tessera_graph::Op::View(tessera_graph::View::Reshape(s)) => {
                s.0.iter_mut().for_each(|e| replace_rows(e, local));
            }
            tessera_graph::Op::View(tessera_graph::View::Expand { to, .. }) => {
                replace_rows(to, local);
            }
            _ => {}
        }
    }
    for p in g.entries.iter_mut().flat_map(|e| &mut e.inputs) {
        p.ty.shape.0.iter_mut().for_each(|e| replace_rows(e, local));
    }
    g
}

/// Turns OpenCL vector literals of `tys` into C brace literals.
pub fn brace_vectors(src: &str, tys: &[&str]) -> String {
    let mut s = src.to_string();
    for ty in tys {
        let head = format!("({ty})(");
        let mut out = String::with_capacity(s.len());
        let mut rest = s.as_str();
        while let Some(pos) = rest.find(&head) {
            out.push_str(&rest[..pos + head.len() - 1]);
            let after = &rest[pos + head.len()..];
            let (end, comma) = close_of(after);
            let (open, close) = if comma { ('{', '}') } else { ('(', ')') };
            out.push(open);
            out.push_str(&after[..end]);
            out.push(close);
            rest = &after[end + 1..];
        }
        out.push_str(rest);
        s = out;
    }
    s
}

/// Closing paren index, and whether a top-level comma came first.
fn close_of(after: &str) -> (usize, bool) {
    let mut depth = 1usize;
    let mut comma = false;
    for (i, ch) in after.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return (i, comma);
                }
            }
            ',' if depth == 1 => comma = true,
            _ => {}
        }
    }
    panic!("unclosed vector literal in: {after}");
}

/// Feature macro and headers that host C fiber harnesses need.
pub const FIBER_C_HEAD: &str = "\
#define _XOPEN_SOURCE 700
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <setjmp.h>
#include <string.h>
#include <ucontext.h>
";
