//! ROCm BF16 WMMA whole-sequence attention for D=64..512.

use tessera_device::{Backend, cuda_prefixed, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Attn, ByBackend, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Tree, sites,
};

mod base {
    use super::check_site;
    use tessera_lower::{Draft, T, Tree};

    tessera_kernel_registry::kernel_base! {
        kernel "flash_mma";
        abstract {}
        concrete {
            t128: RFLASH_T128 = 128;
            t256: RFLASH_T256 = 256;
            d256_bk: RFLASH_D256_BK = 32, knob 16..=32;
            d512_bk: RFLASH_D512_BK = 32, knob 16..=32;
            waves: RFLASH_WAVES = 0, knob 1..=16, unset;
        }
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        check_site(tree, at, port)
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["t128", "t256", "d256_bk", "d512_bk"]
    }
}

tessera_lower::kernel_module! {
    file = "flash_mma/flash_mma.cu",
    base = base,
    rule = "rocm_flash_mma",
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = match self.a.width {
        512 => "rocm_flash_mma512",
        256 => "rocm_flash_mma256",
        _ => "rocm_flash_mma",
    },
    sizes = self.a.sizes(),
    work = self.a.seqs * self.a.heads * self.a.queries * self.a.seen() * self.a.width,
    accepts = rf_accepts,
    emits = rf_emits,
    needs = self.needs(),
    order = Order::PerConfig,
    source = self.source(),
    launches = RocmFlashMma::launches,
    load = RocmFlashMma::load,
    load_key = tessera_lower::load_key((
        self.a.load_key(),
        self.scale.to_bits(),
        self.y_bf16,
        self.tune,
    )),
    unproven,
)]
struct RocmFlashMma {
    a: Attn,
    scale: f32,
    y_bf16: bool,
    tune: base::Tune,
}

impl RocmFlashMma {
    fn geometry(&self) -> (usize, usize, usize, usize) {
        match self.a.width {
            64 => (64, 32, 128, 16_384),
            128 => (64, 32, 128, 32_768),
            256 => {
                let bk = self.tune.d256_bk();
                let smem = if bk == 32 { 32_768 } else { 28_672 };
                (32, bk, 128, smem)
            }
            _ => {
                let bk = self.tune.d512_bk();
                let smem = if bk == 32 { 65_536 } else { 57_344 };
                (32, bk, 256, smem)
            }
        }
    }

    fn needs(&self) -> Needs {
        let (_, _, threads, smem) = self.geometry();
        Needs {
            tile: true,
            ..needs(Backend::Rocm, smem, threads)
        }
    }

    fn source(&self) -> Source {
        let mut src = PORT.source(
            (self.tune, Some(("RFLASH_D", self.a.width))),
            "tessera_rocm_flash_mma",
        );
        if self.y_bf16
            && let Source::Fixed { text, .. } = &mut src
        {
            let prefixed = cuda_prefixed(text[Backend::Rocm], [("Y_BF16", 1)]);
            *text = ByBackend::from_fn(|_| prefixed);
        }
        src
    }

    fn load(&self, len: usize) -> Option<Load> {
        let (bq, bk, threads, smem) = self.geometry();
        let q_tiles = self.a.queries.div_ceil(bq);
        let grid_wgs = q_tiles * self.a.heads * self.a.seqs;
        let seen = self.a.seen() as f64;
        let kv_bytes = 2.0 * seen * (self.a.kv_heads * self.a.width * q_tiles * self.a.seqs) as f64;
        let tile_cells = (bq * bk) as f64;
        let inv_t = 1.0 / threads as f64;
        let out_elem = if self.y_bf16 { 2.0 } else { 4.0 };
        Some(Load {
            threads: grid_wgs * threads,
            group: threads,
            group_bytes: smem as f64,
            trips: (seen / bk as f64).ceil().max(1.0),
            trip: Ops {
                bf16_flops: 4.0 * tile_cells * self.a.width as f64 * inv_t,
                special: tile_cells * inv_t,
                float: 3.0 * tile_cells * inv_t,
                loads: 8.0,
                ..Ops::default()
            },
            reads: vec![2.0 * len as f64, kv_bytes, kv_bytes],
            written: out_elem * len as f64,
            flight: 16.0,
        })
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        let (bq, _, threads, _) = self.geometry();
        let mut args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::value(&self.scale),
        ];
        args.extend(self.a.args());
        args.extend(self.a.reach());
        vec![Launch {
            args,
            shape: Shape::Grid {
                across: self.a.queries.div_ceil(bq),
                down: self.a.heads * self.a.seqs,
                threads,
            },
        }]
    }
}

fn rf_accepts(_: &RocmFlashMma, input: usize, form: &dyn Stored) -> bool {
    input > 2 || form.name() == "bf16"
}

fn rf_emits(k: &RocmFlashMma, form: &dyn Stored) -> bool {
    form.name() == if k.y_bf16 { "bf16" } else { "f32" }
}

/// Whole 16-bit sequences on ROCm WMMA tiles.
fn check_site(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    let site = tree
        .site::<sites::Attend>(at)
        .filter(|s| s.packed.is_none() && s.rows.is_none())?;
    let a = site.sizes;
    if !matches!(a.width, 64 | 128 | 256 | 512)
        || a.queries == 0
        || a.seqs == 0
        || a.heads == 0
        || a.queries > u32::MAX as usize
        || a.keys.most() > u32::MAX as usize
        || a.seen() > u32::MAX as usize
        || a.seqs.checked_mul(a.heads).is_none_or(|g| g > 65_535)
    {
        return None;
    }
    for (what, form) in [
        ("query", site.q_form),
        ("key", a.k_form),
        ("value", a.v_form),
    ] {
        if form.name() != "bf16" {
            return Some(Err(format!("{what} form {} (requires bf16)", form.name())));
        }
    }
    if a.kv_heads == 0 || !a.heads.is_multiple_of(a.kv_heads) {
        return Some(Err(format!(
            "{} heads over {} key heads",
            a.heads, a.kv_heads
        )));
    }
    if a.keys.runtime() && a.seqs > 1 {
        return None;
    }
    let target = Target {
        rows: a.queries as u64,
        chip: &tree.chip,
    };
    let tune = port.tune(&tree.knobs, &target);
    if a.width == 256 && !matches!(tune.d256_bk(), 16 | 32) {
        return Some(Err(format!(
            "d256_bk={} (requires 16 or 32)",
            tune.d256_bk()
        )));
    }
    if a.width == 512 && !matches!(tune.d512_bk(), 16 | 32) {
        return Some(Err(format!(
            "d512_bk={} (requires 16 or 32)",
            tune.d512_bk()
        )));
    }
    let kernel = RocmFlashMma {
        a,
        scale: site.scale,
        y_bf16: a.out_form.name() == "bf16",
        tune,
    };
    let draft = Draft::new(
        kernel,
        [Read::Node(site.q), Read::Node(site.k), Read::Node(site.v)],
        a.seqs * site.out(),
    );
    Some(Ok(vec![draft]))
}
