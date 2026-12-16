//! Moves bytes between ranks over handles the front end opened.

mod arx;
#[cfg(test)]
mod arx_test;
mod control;
mod fabric;
mod ibv;
mod link;
mod memory;
mod pace;
mod pin;
mod pin_cpu;
#[cfg(test)]
mod pin_cpu_test;
mod shared;
mod shm;
#[cfg(test)]
mod socket_link;
mod sockets;
mod verbs;
mod verbs_lane;
mod verbs_link;
mod words;

pub use arx::{ArxLink, ArxMem, single_lane_for};
pub use control::{CONTROL_CAPACITY, CONTROL_MAX_INLINE, ControlTransport};
pub use fabric::{Fabric, Port};
pub use link::{Blocking, Link, Put, Span, exchange_regions};
pub use memory::Memory;
pub use pin::{Pinned, Pinning};
pub use shared::{Backed, HostPool, SharedPool};
pub use shm::{Shm, ShmLink};
pub use sockets::Sockets;
pub use verbs::Verbs;
pub use verbs_link::VerbsLink;
pub use words::{Reader, Writer};

use std::io;

/// Moves bytes between ranks. One round trip per call.
pub trait Transport {
    fn rank(&self) -> u32;
    fn ranks(&self) -> u32;
    /// Max bytes accepted by one `exchange` call, if bounded.
    fn max_exchange(&self) -> Option<usize> {
        None
    }
    /// Every rank's bytes, in rank order, `mine` among them.
    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, Error>;
}

impl<T: Transport + ?Sized> Transport for Box<T> {
    fn rank(&self) -> u32 {
        (**self).rank()
    }

    fn ranks(&self) -> u32 {
        (**self).ranks()
    }

    fn max_exchange(&self) -> Option<usize> {
        (**self).max_exchange()
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        (**self).exchange(mine)
    }
}

/// The parts summed in rank order. Every rank agrees.
pub fn summed<'a>(parts: impl Iterator<Item = &'a [f32]>, wire: impl Fn(f32) -> f32) -> Vec<f32> {
    let mut stack: [&'a [f32]; 8] = [&[]; 8];
    let mut count = 0usize;
    let mut overflow: Vec<&'a [f32]> = Vec::new();
    for p in parts {
        if count < stack.len() && overflow.is_empty() {
            stack[count] = p;
            count += 1;
        } else {
            if overflow.is_empty() {
                overflow.extend_from_slice(&stack[..count]);
            }
            overflow.push(p);
        }
    }
    let slices: &[&'a [f32]] = if overflow.is_empty() {
        &stack[..count]
    } else {
        &overflow
    };
    let (&first, rest) = slices.split_first().expect("a rank");
    let n = first.len();
    let mut sum: Vec<f32> = Vec::with_capacity(n);
    const TILE: usize = 4096;
    let mut at = 0;
    while at < n {
        let end = (at + TILE).min(n);
        let tail: &[&'a [f32]] = match rest {
            [p1, p2, p3, tail @ ..] => {
                sum.extend(
                    first[at..end]
                        .iter()
                        .zip(&p1[at..end])
                        .zip(&p2[at..end])
                        .zip(&p3[at..end])
                        .map(|(((&a, &b), &c), &d)| ((wire(a) + wire(b)) + wire(c)) + wire(d)),
                );
                tail
            }
            [p1, p2] => {
                sum.extend(
                    first[at..end]
                        .iter()
                        .zip(&p1[at..end])
                        .zip(&p2[at..end])
                        .map(|((&a, &b), &c)| (wire(a) + wire(b)) + wire(c)),
                );
                &[]
            }
            [p1] => {
                sum.extend(
                    first[at..end]
                        .iter()
                        .zip(&p1[at..end])
                        .map(|(&a, &b)| wire(a) + wire(b)),
                );
                &[]
            }
            [] => {
                sum.extend(first[at..end].iter().map(|&a| wire(a)));
                &[]
            }
        };
        let dst = &mut sum[at..end];
        let (groups, rem) = tail.as_chunks::<4>();
        for grp in groups {
            let (p0, p1, p2, p3) = (
                &grp[0][at..end],
                &grp[1][at..end],
                &grp[2][at..end],
                &grp[3][at..end],
            );
            for ((((d, &a), &b), &c), &e) in dst.iter_mut().zip(p0).zip(p1).zip(p2).zip(p3) {
                *d = (((*d + wire(a)) + wire(b)) + wire(c)) + wire(e);
            }
        }
        for part in rem {
            for (d, &b) in dst.iter_mut().zip(&part[at..end]) {
                *d += wire(b);
            }
        }
        at = end;
    }
    sum
}

/// The slice `range` of parts summed in rank order.
pub fn summed_slice<'a>(
    parts: impl Iterator<Item = &'a [f32]>,
    range: std::ops::Range<usize>,
    wire: impl Fn(f32) -> f32,
) -> Vec<f32> {
    summed(parts.map(|p| &p[range.clone()]), wire)
}

/// The parts' `rows` rows, joined in rank order.
pub fn gathered<P: AsRef<[u8]>>(parts: &[P], rows: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.as_ref().len()).sum());
    for r in 0..rows {
        for p in parts {
            let p = p.as_ref();
            let width = p.len() / rows;
            out.extend_from_slice(&p[r * width..(r + 1) * width]);
        }
    }
    out
}

/// Joins each rank's contiguous rows in rank order.
pub fn gathered_rows<P: AsRef<[u8]>>(parts: &[P]) -> Vec<u8> {
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.as_ref().len()).sum());
    for p in parts {
        out.extend_from_slice(p.as_ref());
    }
    out
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("io: {0}")]
    Io(#[from] io::Error),
    /// A handle, slot or round the ranks do not fit.
    #[error("fit: {0}")]
    Fit(String),
    /// The RDMA devices or a peer failed.
    #[error("link: {0}")]
    Link(String),
}

#[cfg(test)]
mod comm_test;
#[cfg(test)]
mod fabric_test;
#[cfg(test)]
mod ibv_test;
#[cfg(test)]
mod pace_test;
#[cfg(test)]
mod shared_test;
