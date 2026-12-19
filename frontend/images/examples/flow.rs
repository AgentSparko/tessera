//! Times FLUX.2 transformer steps on noise at one latent size.

use std::time::Instant;
use tessera_bundle::LoraSpec;
use tessera_images::flow::Flow;

/// Text rows klein pads every prompt to.
const TEXT: usize = 512;

fn main() -> Result<(), tessera_tasks::Error> {
    let mut args: Vec<String> = std::env::args().collect();
    let mut loras = Vec::new();
    while let Some(at) = args.iter().position(|a| a == "--lora") {
        let raw = args
            .get(at + 1)
            .cloned()
            .ok_or("missing value for --lora")?;
        args.drain(at..at + 2);
        loras.push(LoraSpec::parse_lora(&raw)?);
    }
    let [_, dir, side, steps] = args.as_slice() else {
        return Err(
            "usage: flow [--lora <path[:scale]>]... <model dir> <latent side> <steps>".into(),
        );
    };
    let (side, steps): (usize, usize) = (side.parse()?, steps.parse()?);
    let started = Instant::now();
    let mut flow = Flow::open(
        dir.as_ref(),
        &tessera_frontend_settings::read(),
        [1, TEXT, side * side],
        (&Default::default(), &Default::default()),
        &loras,
        &Default::default(),
    )?;
    eprintln!("opened in {:?}", started.elapsed());
    let mut x: Vec<f32> = (0..side * side * 128)
        .map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0)
        .collect();
    let cfg = std::fs::read_to_string(std::path::Path::new(dir).join("transformer/config.json"))?;
    let text_dim = serde_json::from_str::<serde_json::Value>(&cfg)?["joint_attention_dim"]
        .as_u64()
        .ok_or("missing joint_attention_dim")? as usize;
    let text = vec![0.5f32; TEXT * text_dim];
    for k in 0..steps {
        let started = Instant::now();
        let v = flow.velocity(&x, &text, [side, side], 1.0 - k as f32 / steps as f32)?;
        x.iter_mut()
            .zip(&v)
            .for_each(|(x, v)| *x -= v / steps as f32);
        eprintln!("step {k}: {:?}", started.elapsed());
        if k == 0 {
            let _ = flow.take_profile();
        }
    }
    if steps > 1
        && let Some(profile) = flow.take_profile()
    {
        let launches = (steps - 1) as u64;
        eprintln!(
            "profile of {launches} launches:\n{}",
            profile.report(launches)
        );
    }
    Ok(())
}
