//! Sizes, reads and ports the joint-row transformers share.

use serde::de::DeserializeOwned;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::port;
use tessera_trace::DimName::*;
use tessera_trace::hf::HEADS;
use tessera_trace::{DType, EntryKind, Model, Role, Tensor};

/// Heads, hidden width, MLP ratio and RoPE axes.
pub(crate) fn read_heads<R, const N: usize>(k: &mut Keys) -> (u64, u64, R, [u64; N])
where
    R: DeserializeOwned + Default,
{
    let heads = k.read(&At::top(), HEADS);
    let head_dim: u64 = k.need(&["attention_head_dim"]);
    let ratio: R = k.need(&["mlp_ratio"]);
    let axes: Vec<u64> = k.need(&["axes_dims_rope"]);
    let axes = match <[u64; N]>::try_from(axes) {
        Ok(a) if a.iter().sum::<u64>() == head_dim => a,
        _ => {
            let why = format!("the graph takes {N} axes that fill attention_head_dim");
            k.misfit("axes_dims_rope", why);
            [0; N]
        }
    };
    (heads, heads * head_dim, ratio, axes)
}

/// Sizes of a joint-row transformer, with model fields `M`.
pub struct Joint<M, const N: usize> {
    pub hidden: u64,
    pub heads: u64,
    pub ffn: u64,
    /// Width of the text encoder's rows.
    pub text_dim: u64,
    /// The most text rows in a launch. Image rows follow.
    pub text: u64,
    /// Channels each RoPE axis turns, in order.
    pub axes: [u64; N],
    pub eps: f32,
    pub max_seqs: u64,
    /// The most image rows in one launch.
    pub max_rows: u64,
    pub model: M,
}

impl<M, const N: usize> Joint<M, N> {
    /// Reads shared keys. `model` reads its keys before `eps`.
    pub(crate) fn read_with<R: DeserializeOwned + Default>(
        k: &mut Keys,
        [max_seqs, text, max_rows]: [u64; 3],
        text_key: &str,
        ffn: impl FnOnce(u64, R) -> u64,
        model: impl FnOnce(&mut Keys) -> M,
    ) -> Self {
        let (heads, hidden, ratio, axes) = read_heads::<R, N>(k);
        Self {
            hidden,
            heads,
            ffn: ffn(hidden, ratio),
            text_dim: k.need(&[text_key]),
            text,
            axes,
            model: model(&mut *k),
            eps: k.need(&["eps"]),
            max_seqs,
            max_rows,
        }
    }
}

/// Image, text, `T` sinusoid rows, then `N` position axes.
pub(crate) fn joint_entry<const T: usize, const N: usize>(
    m: &Model,
    latent: u64,
    time: u64,
) -> ([Tensor; 2], [Tensor; T], [Tensor; N]) {
    let mut ports = vec![
        port(
            Role::Tokens,
            vec![Seqs.into(), Rows.into(), latent.into()],
            DType::F32,
        ),
        port(
            Role::Keys,
            vec![Seqs.into(), Context.into(), Embedding.into()],
            DType::F32,
        ),
    ];
    for _ in 0..T {
        ports.push(port(Role::Keys, vec![Seqs.into(), time.into()], DType::F32));
    }
    for _ in 0..N {
        let joint = vec![Seqs.into(), Context + Rows];
        ports.push(port(Role::Positions, joint, DType::U32));
    }
    let mut all = m.entry_many(EntryKind::Forward, &ports);
    let ids = all.split_off(2 + T);
    let times = all.split_off(2);
    let fail = "port count";
    (
        all.try_into().ok().expect(fail),
        times.try_into().ok().expect(fail),
        ids.try_into().ok().expect(fail),
    )
}
