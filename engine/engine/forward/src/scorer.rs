//! Device-resident dense vector similarity scorer (`Q @ D^T`).

use crate::Model;
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use tessera_engine_hooks::Error;
use tessera_graph::{
    DType, Dim, DimExpr, DimName, Entry, EntryKind, Graph, Node, NodeId, Numerics, Op, Output,
    Placement, Port, Role, Shape, TensorType, verify,
};
use tessera_interp::Tensor;
use tessera_lower::{Recipe, Settings};

const DOCS: DimName = DimName::named("Docs");

fn score_graph(dim: usize) -> Result<Graph, Error> {
    let d = DimExpr::Const(dim as u64);
    let docs_ty = TensorType {
        shape: Shape(vec![DOCS.into(), d.clone()]),
        dtype: DType::F32,
        placement: Placement::Replicated,
    };
    let q_ty = TensorType {
        shape: Shape(vec![DimName::Rows.into(), d]),
        dtype: DType::F32,
        placement: Placement::Replicated,
    };
    let out_ty = TensorType {
        shape: Shape(vec![DimName::Rows.into(), DOCS.into()]),
        dtype: DType::F32,
        placement: Placement::Replicated,
    };
    let mut g = Graph::new(vec![
        Dim::bounded(DOCS, 1 << 20),
        Dim::bounded(DimName::Rows, 64),
    ]);
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 0 },
        args: Vec::new(),
        ty: docs_ty.clone(),
        numerics: None,
    });
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 1 },
        args: Vec::new(),
        ty: q_ty.clone(),
        numerics: None,
    });
    g.nodes.push(Node {
        op: Op::Matmul,
        args: vec![NodeId(1), NodeId(0)],
        ty: out_ty,
        numerics: Some(Numerics::default()),
    });
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![
            Port {
                role: Role::Taps,
                ty: docs_ty,
            },
            Port {
                role: Role::Taps,
                ty: q_ty,
            },
        ],
        outputs: vec![Output {
            node: NodeId(2),
            role: Role::Logits,
        }],
    });
    verify(&g)?;
    Ok(g)
}

enum Cmd {
    Set {
        idx: usize,
        vec: Vec<f32>,
    },
    Score {
        queries: Vec<Vec<f32>>,
        reply: mpsc::SyncSender<Result<(Vec<f32>, usize), Error>>,
    },
}

struct Worker {
    dim: usize,
    model: Model,
    docs: Vec<f32>,
    count: usize,
    dirty: bool,
    staged: Option<Tensor>,
}

impl Worker {
    fn set(&mut self, idx: usize, vec: &[f32]) {
        if vec.len() != self.dim {
            return;
        }
        if idx >= self.count {
            self.count = idx + 1;
            self.docs.resize(self.count * self.dim, 0.0);
        }
        self.docs[idx * self.dim..(idx + 1) * self.dim].copy_from_slice(vec);
        self.dirty = true;
    }

    fn score(&mut self, queries: &[Vec<f32>]) -> Result<(Vec<f32>, usize), Error> {
        if self.count == 0 || queries.is_empty() {
            return Ok((Vec::new(), self.count));
        }
        let mut q_flat = Vec::with_capacity(queries.len() * self.dim);
        for q in queries {
            if q.len() != self.dim {
                return Err(Error::Rows);
            }
            q_flat.extend_from_slice(q);
        }
        let q_t = Tensor::f32(vec![queries.len(), self.dim], q_flat);
        let static_prefix = if self.dirty || self.staged.is_none() {
            self.staged = Some(Tensor::f32(vec![self.count, self.dim], self.docs.clone()));
            self.dirty = false;
            0
        } else {
            1
        };
        let docs_t = self.staged.as_ref().expect("staged docs");
        let outs = self.model.run_refs_static(&[docs_t, &q_t], static_prefix)?;
        let vals = outs[0].floats().map_err(|_| Error::Rows)?.to_vec();
        Ok((vals, self.count))
    }
}

/// Runs batched dense dot products with a device-resident matrix.
pub struct DenseScorer {
    tx: Option<mpsc::Sender<Cmd>>,
    handle: Option<JoinHandle<()>>,
}

impl DenseScorer {
    /// Opens a dense matmul scorer on the backend in `settings`.
    pub fn open(dim: usize, settings: &Settings) -> Result<Self, Error> {
        if dim == 0 {
            return Err(Error::Rows);
        }
        let g = score_graph(dim)?;
        let settings = settings.clone();
        let (tx, rx) = mpsc::channel::<Cmd>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), Error>>(1);
        let handle = thread::Builder::new()
            .name("recall-scorer".into())
            .spawn(move || {
                let model = match Model::open_lazy(g, &Recipe::default(), &settings) {
                    Ok(m) => m.bucketed(&[DOCS]),
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));
                let mut w = Worker {
                    dim,
                    model,
                    docs: Vec::new(),
                    count: 0,
                    dirty: true,
                    staged: None,
                };
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        Cmd::Set { idx, vec } => w.set(idx, &vec),
                        Cmd::Score { queries, reply } => {
                            let _ = reply.send(w.score(&queries));
                        }
                    }
                }
            })
            .map_err(|_| Error::Rows)?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                handle: Some(handle),
            }),
            Ok(Err(e)) => {
                let _ = handle.join();
                Err(e)
            }
            Err(_) => {
                let _ = handle.join();
                Err(Error::Rows)
            }
        }
    }

    /// Stores one unit vector at document slot `idx`.
    pub fn set(&mut self, idx: usize, vec: &[f32]) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Cmd::Set {
                idx,
                vec: vec.to_vec(),
            });
        }
    }

    /// Returns `[queries.len(), count]` dot products via the active device.
    pub fn score(&mut self, queries: &[Vec<f32>]) -> Result<(Vec<f32>, usize), Error> {
        let Some(tx) = &self.tx else {
            return Err(Error::Rows);
        };
        let (reply, rx) = mpsc::sync_channel(1);
        tx.send(Cmd::Score {
            queries: queries.to_vec(),
            reply,
        })
        .map_err(|_| Error::Rows)?;
        rx.recv().map_err(|_| Error::Rows)?
    }
}

impl Drop for DenseScorer {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
