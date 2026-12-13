//! Cranelift lowering for CPU conv, softmax, batched, and view intrinsics.

use crate::expr::Val;
use crate::lower::{Kind, Lowerer, Res};
use cranelift_codegen::ir::{InstBuilder, StackSlotData, StackSlotKind, Value, types};
use tessera_codegen::form::Read;
use tessera_codegen::ir::Expr;

fn w_helper(prefix: &str, read: Read) -> Res<&'static str> {
    match (prefix, read) {
        ("near", Read::F32) => Ok("near_dots_f32"),
        ("near", Read::Bf16) => Ok("near_dots_bf16"),
        ("near", Read::F16) => Ok("near_dots_f16"),
        ("near", Read::Fp8) => Ok("near_dots_fp8"),
        ("dw", Read::F32) => Ok("dwconv_f32"),
        ("dw", Read::Bf16) => Ok("dwconv_bf16"),
        ("dw", Read::F16) => Ok("dwconv_f16"),
        ("dw", Read::Fp8) => Ok("dwconv_fp8"),
        (_, other) => Err(format!("no {prefix} helper over {other:?}")),
    }
}

impl Lowerer<'_, '_> {
    fn buf_triple(&self, expr: &Expr) -> Res<(Read, Value, Value, Value)> {
        let Expr::Var(name) = expr else {
            return Err("conv intrinsic names its buffers".into());
        };
        let Kind::Buffer {
            form,
            ptr,
            len,
            skip,
        } = self.kind(name)?
        else {
            return Err(format!("`{name}` is not a buffer"));
        };
        Ok((form.read(), ptr, len, skip))
    }

    fn emit_packed_call(&mut self, name: &'static str, call: &[Value]) -> Val {
        let step = std::mem::size_of::<usize>();
        let align = step.trailing_zeros() as u8;
        let slot = self.b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (call.len() * step) as u32,
            align,
        ));
        for (i, &val) in call.iter().enumerate() {
            self.b
                .ins()
                .stack_store(self.ptr, val, slot, (i * step) as i32);
        }
        let ptr = self.b.ins().stack_addr(self.ptr, slot, 0);
        self.call(name, &[ptr]);
        Val::S(self.iconst(types::I8, 0))
    }

    pub(crate) fn emit_near_dots(&mut self, args: &[Expr], t: Value) -> Res<Val> {
        let [
            out,
            col_cols,
            n,
            x,
            ids,
            w,
            bias,
            resid,
            row0,
            rows,
            pixels,
            in_pixels,
            cin,
            taps_flags,
        ] = args
        else {
            return Err("near_dots takes fourteen arguments".into());
        };
        let mut call = Vec::with_capacity(26);
        let mut w_read = Read::F32;
        for (idx, expr) in [out, x, ids, w, bias, resid].into_iter().enumerate() {
            let (read, ptr, len, skip) = self.buf_triple(expr)?;
            if idx == 3 {
                w_read = read;
            }
            call.extend([ptr, len, skip]);
        }
        let f = w_helper("near", w_read)?;
        for s in [col_cols, n, row0, rows, pixels, in_pixels, cin, taps_flags] {
            call.push(self.index(s, t)?);
        }
        Ok(self.emit_packed_call(f, &call))
    }

    pub(crate) fn emit_dw_conv(&mut self, args: &[Expr], t: Value) -> Res<Val> {
        let [
            out,
            x,
            ids,
            w,
            bias,
            resid,
            row0,
            rows,
            pixels,
            in_pixels,
            channels,
            taps_flags,
        ] = args
        else {
            return Err("dw_conv takes twelve arguments".into());
        };
        let mut call = Vec::with_capacity(24);
        let mut w_read = Read::F32;
        for (idx, expr) in [out, x, ids, w, bias, resid].into_iter().enumerate() {
            let (read, ptr, len, skip) = self.buf_triple(expr)?;
            if idx == 3 {
                w_read = read;
            }
            call.extend([ptr, len, skip]);
        }
        let f = w_helper("dw", w_read)?;
        for s in [row0, rows, pixels, in_pixels, channels, taps_flags] {
            call.push(self.index(s, t)?);
        }
        Ok(self.emit_packed_call(f, &call))
    }

    fn emit_host_op(
        &mut self,
        name: &'static str,
        bufs: &[Expr],
        scalars: &[Expr],
        t: Value,
    ) -> Res<Val> {
        let mut call = Vec::with_capacity(bufs.len() * 3 + scalars.len());
        for expr in bufs {
            let (_, ptr, len, skip) = self.buf_triple(expr)?;
            call.extend([ptr, len, skip]);
        }
        for s in scalars {
            call.push(self.index(s, t)?);
        }
        Ok(self.emit_packed_call(name, &call))
    }

    pub(crate) fn emit_softmax_rows(&mut self, args: &[Expr], t: Value) -> Res<Val> {
        if args.len() != 5 {
            return Err("softmax_rows takes five arguments".into());
        }
        self.emit_host_op("softmax_rows_f32", &args[..2], &args[2..], t)
    }

    pub(crate) fn emit_batched_dots(&mut self, args: &[Expr], t: Value) -> Res<Val> {
        if args.len() != 10 {
            return Err("batched_dots takes ten arguments".into());
        }
        self.emit_host_op("batched_dots_f32", &args[..3], &args[3..], t)
    }

    pub(crate) fn emit_copy_join(&mut self, args: &[Expr], t: Value) -> Res<Val> {
        if args.len() != 8 {
            return Err("copy_join takes eight arguments".into());
        }
        self.emit_host_op("copy_join_raw", &args[..3], &args[3..], t)
    }

    pub(crate) fn emit_copy_strided(&mut self, args: &[Expr], t: Value) -> Res<Val> {
        if args.len() != 13 {
            return Err("copy_strided takes thirteen arguments".into());
        }
        self.emit_host_op("copy_strided_raw", &args[..2], &args[2..], t)
    }
}
