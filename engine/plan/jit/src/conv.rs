//! Cranelift lowering for CPU near-conv and depthwise-conv intrinsics.

use crate::expr::Val;
use crate::lower::{Kind, Lowerer, Res};
use cranelift_codegen::ir::{Value, types};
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
        self.call(f, &call);
        Ok(Val::S(self.iconst(types::I8, 0)))
    }

    pub(crate) fn emit_dw_conv(&mut self, args: &[Expr], t: Value) -> Res<Val> {
        let [
            out,
            x,
            ids,
            w,
            bias,
            row0,
            rows,
            pixels,
            in_pixels,
            channels,
            taps_flags,
        ] = args
        else {
            return Err("dw_conv takes eleven arguments".into());
        };
        let mut call = Vec::with_capacity(21);
        let mut w_read = Read::F32;
        for (idx, expr) in [out, x, ids, w, bias].into_iter().enumerate() {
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
        self.call(f, &call);
        Ok(Val::S(self.iconst(types::I8, 0)))
    }
}
