//! Rictus NNUE trainer: `(768 -> N) x 2 -> B outputs`, SCReLU, bullet's `Chess768` inputs.
//! Usage: rictus-trainer <data.bin> <net_id> [hidden=128] [superbatches=20] [batches_per_superbatch=6104] [wdl=0.75] [scale=160]
//!        rictus-trainer eval <checkpoint_dir> <hidden> <fen>...   (prints scale * raw output, to cross-check the engine)
//! Environment: RICTUS_BUCKETS=1|8 (output buckets by piece count, `(pieces - 2) / 4` for 8; default 1).
//!              RICTUS_KB=2|4|8 (needs RICTUS_BUCKETS=8; 1 is read as 8): king-bucketed mirrored inputs, `kb_layout` below = `nnue::kb_layout` in the engine, with a
//!              factoriser (shared 768 weights) that is merged into the bucket columns when the net is saved.
//!              RICTUS_DEEP=1 (needs RICTUS_BUCKETS=8): research net with two more layers of 32 after the accumulator; saved as floats,
//!              not loadable by the engine, compared through `eval`.
//!              RICTUS_LAYERS=16 (needs RICTUS_BUCKETS=8): layered net. The two halves of each accumulator are multiplied together, then
//!              hidden -> 16 -> 32 -> 1 with one set of weights per output bucket. RICTUS_KB (1, 2, 4 or 8) then picks the mirrored king buckets;
//!              without it the inputs are the plain 768. File: see `Net::from_bytes` in the engine.
//!              RICTUS_WDL_START=0.25: the weight of the result goes in a straight line from there to `wdl` over the training (default: constant).
//!              RICTUS_THREADS, RICTUS_BATCH: loading threads (2) and batch size (16384).
//! Quantisation (QA=255, QB=64) must match the engine's inference (`src/nnue.rs`).
use bullet_lib::{
    game::{
        inputs::{get_num_buckets, Chess768, ChessBucketsMirrored},
        outputs::MaterialCount,
    },
    nn::{
        optimiser::{AdamW, AdamWParams},
        InitSettings, Shape,
    },
    trainer::{
        save::SavedFormat,
        schedule::{lr, wdl, TrainingSchedule, TrainingSteps},
        settings::LocalSettings,
    },
    value::{loader::DirectSequentialDataLoader, ValueTrainerBuilder},
};

const QA: i16 = 255;
const QB: i16 = 64;
/// Precision of the first layer of a layered net; its weights stay within +-0.5 so that the engine can add up two groups of inputs in 16 bits.
const Q1: i16 = 128;

/// Must equal `nnue::kb_layout` in the engine (indexed rank * 4 + file for files a-d, rank 0 = own back rank).
fn kb_layout(kb: usize) -> [usize; 32] {
    match kb {
        8 => [0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7],
        4 => [0, 0, 0, 1, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        2 => [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        _ => panic!("RICTUS_KB must be 2, 4 or 8"),
    }
}

/// Everything after the net is built; the builder type differs with and without output buckets, so this is a macro.
macro_rules! finish {
    ($trainer:ident, $eval_mode:expr, $data:expr, $a:expr, $net_id:expr, $scale:expr, $wdl_blend:expr, $superbatches:expr, $batches:expr) => {
        if $eval_mode {
            // RICTUS_SCALE must be the scale the net was trained with (default 160)
            let eval_scale: f32 = std::env::var("RICTUS_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(160.0);
            $trainer.load_from_checkpoint($data);
            for fen in &$a[2..] {
                println!("{fen} => {:.2}", eval_scale * $trainer.eval(fen));
            }
            return;
        }
        // An interrupted training goes on from its last checkpoint but one (a power cut may have spoilt the last): same rates, same place in the data.
        let at = |n: usize| format!("checkpoints/{}-{n}", $net_id);
        let done = (1..$superbatches).rev().find(|&n| std::path::Path::new(&at(n + 1)).exists()).unwrap_or(0);
        if done > 0 {
            println!("going on after superbatch {done}");
            $trainer.load_from_checkpoint(&at(done));
        }
        let schedule = TrainingSchedule {
            net_id: $net_id.clone(),
            eval_scale: $scale,
            steps: TrainingSteps { batch_size: env("RICTUS_BATCH", 16_384), batches_per_superbatch: $batches, start_superbatch: done + 1, end_superbatch: $superbatches },
            wdl_scheduler: wdl::LinearWDL { start: std::env::var("RICTUS_WDL_START").map_or($wdl_blend, |v| v.parse().expect("a number")), end: $wdl_blend },
            lr_scheduler: lr::CosineDecayLR { initial_lr: 0.001, final_lr: 0.001 * 0.3f32.powi(5), final_superbatch: $superbatches },
            save_rate: 1,
        };
        let settings = LocalSettings { threads: env("RICTUS_THREADS", 2), test_set: None, output_directory: "checkpoints", batch_queue_size: 32 };
        $trainer.run(&schedule, &settings, &DirectSequentialDataLoader::new(&[$data.as_str()]));
    };
}

/// RICTUS_LOSS_POW=p: |sigmoid(output) - target|^p instead of the squared error (default 2 = the squared error, unchanged).
/// The library wants a plain function pointer (no captures), so the exponent is read from the environment inside the closure.
macro_rules! loss {
    () => {
        |output, target| {
            let p: f32 = std::env::var("RICTUS_LOSS_POW").ok().and_then(|v| v.parse().ok()).unwrap_or(2.0);
            let o = output.sigmoid();
            if p == 2.0 { o.squared_error(target) } else { o.power_error(target, p) }
        }
    };
}

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().map_or(default, |v| v.parse().expect("a number"))
}

fn main() {
    match std::env::var("RICTUS_BUCKETS").as_deref() {
        Ok("8") => run::<8>(),
        Ok("1") | Err(_) => run::<1>(),
        Ok(other) => panic!("RICTUS_BUCKETS must be 1 or 8, got {other}"),
    }
}

fn run<const B: usize>() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let eval_mode = a.first().map(String::as_str) == Some("eval");
    let a = if eval_mode { a[1..].to_vec() } else { a };
    let data = a.first().expect("usage: rictus-trainer <data.bin> <net_id> [hidden] [superbatches] [batches] [wdl] [scale]");
    let net_id = a.get(1).cloned().unwrap_or_default();
    let arg = |i: usize, d: f32| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let hidden = if eval_mode { arg(1, 128.0) as usize } else { arg(2, 128.0) as usize };
    let superbatches = arg(3, 20.0) as usize;
    let batches = arg(4, 6104.0) as usize;
    let wdl_blend = arg(5, 0.75);
    let scale = arg(6, 160.0);

    if B == 1 {
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(Chess768)
            .save_format(&[
                SavedFormat::id("l0w").round().quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(loss!())
            .build(|builder, stm_inputs, ntm_inputs| {
                let l0 = builder.new_affine("l0", 768, hidden);
                let l1 = builder.new_affine("l1", 2 * hidden, 1);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                l1.forward(stm_hidden.concat(ntm_hidden))
            });
        finish!(trainer, eval_mode, data, a, net_id, scale, wdl_blend, superbatches, batches);
        return;
    }

    if std::env::var("RICTUS_DEEP").is_ok() {
        assert_eq!(B, 8, "RICTUS_DEEP needs RICTUS_BUCKETS=8");
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(Chess768)
            .output_buckets(MaterialCount::<B>)
            .save_format(&[
                SavedFormat::id("l0w"),
                SavedFormat::id("l0b"),
                SavedFormat::id("l1w"),
                SavedFormat::id("l1b"),
                SavedFormat::id("l2w"),
                SavedFormat::id("l2b"),
                SavedFormat::id("l3w"),
                SavedFormat::id("l3b"),
            ])
            .loss_fn(loss!())
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                let l0 = builder.new_affine("l0", 768, hidden);
                let l1 = builder.new_affine("l1", 2 * hidden, 32);
                let l2 = builder.new_affine("l2", 32, 32);
                let l3 = builder.new_affine("l3", 32, B);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let h1 = l1.forward(stm_hidden.concat(ntm_hidden)).screlu();
                let h2 = l2.forward(h1).screlu();
                l3.forward(h2).select(output_buckets)
            });
        finish!(trainer, eval_mode, data, a, net_id, scale, wdl_blend, superbatches, batches);
        return;
    }

    let kb_env: usize = std::env::var("RICTUS_KB").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let layer = env("RICTUS_LAYERS", 0);
    if layer > 0 {
        assert_eq!(B, 8, "RICTUS_LAYERS needs RICTUS_BUCKETS=8");
        const LAYER2: usize = 32;
        // l1w stays input by input ([hidden][8 buckets][layer]), l2w and l3w are saved neuron by neuron; everything after l1w is in floats
        let tail = || {
            [
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i8>(Q1),
                SavedFormat::id("l1b"),
                SavedFormat::id("l2w").transpose(),
                SavedFormat::id("l2b"),
                SavedFormat::id("l3w").transpose(),
                SavedFormat::id("l3b"),
            ]
        };
        macro_rules! layers {
            ($builder:ident, $l0:ident, $stm:ident, $ntm:ident, $buckets:ident) => {{
                let l1 = $builder.new_affine("l1", hidden, B * layer);
                let l2 = $builder.new_affine("l2", layer, B * LAYER2);
                let l3 = $builder.new_affine("l3", LAYER2, B);
                let half = |input, from, to| $l0.slice(from, to).forward(input).crelu();
                let stm = half($stm, 0, hidden / 2) * half($stm, hidden / 2, hidden);
                let ntm = half($ntm, 0, hidden / 2) * half($ntm, hidden / 2, hidden);
                let h1 = l1.forward(stm.concat(ntm)).select($buckets).screlu();
                let h2 = l2.forward(h1).select($buckets).screlu();
                l3.forward(h2).select($buckets)
            }};
        }
        let half = AdamWParams { max_weight: 0.5, min_weight: -0.5, ..Default::default() };
        if kb_env == 0 {
            let mut trainer = ValueTrainerBuilder::default()
                .dual_perspective()
                .optimiser(AdamW)
                .inputs(Chess768)
                .output_buckets(MaterialCount::<B>)
                .save_format(&[vec![SavedFormat::id("l0w").round().quantise::<i16>(QA)], tail().to_vec()].concat())
                .loss_fn(loss!())
                .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                    let l0 = builder.new_affine("l0", 768, hidden);
                    l0.init_with_effective_input_size(32);
                    layers!(builder, l0, stm_inputs, ntm_inputs, output_buckets)
                });
            trainer.optimiser.set_params_for_weight("l1w", half);
            finish!(trainer, eval_mode, data, a, net_id, scale, wdl_blend, superbatches, batches);
            return;
        }
        let layout = if kb_env == 1 { [0; 32] } else { kb_layout(kb_env) };
        assert_eq!(get_num_buckets(&layout), kb_env);
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(ChessBucketsMirrored::new(layout))
            .output_buckets(MaterialCount::<B>)
            .save_format(
                &[
                    vec![SavedFormat::id("l0w")
                        .transform(move |store, weights| {
                            let factoriser = store.get("l0f").values.f32().repeat(kb_env);
                            weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                        })
                        .round()
                        .quantise::<i16>(QA)],
                    tail().to_vec(),
                ]
                .concat(),
            )
            .loss_fn(loss!())
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                let l0f = builder.new_weights("l0f", Shape::new(hidden, 768), InitSettings::Zeroed);
                let mut l0 = builder.new_affine("l0", 768 * kb_env, hidden);
                l0.init_with_effective_input_size(32);
                l0.weights = l0.weights + l0f.repeat(kb_env);
                layers!(builder, l0, stm_inputs, ntm_inputs, output_buckets)
            });
        trainer.optimiser.set_params_for_weight("l1w", half);
        let stricter = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
        trainer.optimiser.set_params_for_weight("l0w", stricter);
        trainer.optimiser.set_params_for_weight("l0f", stricter);
        finish!(trainer, eval_mode, data, a, net_id, scale, wdl_blend, superbatches, batches);
        return;
    }
    if kb_env >= 1 {
        let kb_count = if kb_env == 1 { 8 } else { kb_env };
        let layout = kb_layout(kb_count);
        assert_eq!(get_num_buckets(&layout), kb_count);
        assert_eq!(B, 8, "RICTUS_KB needs RICTUS_BUCKETS=8");
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(ChessBucketsMirrored::new(layout))
            .output_buckets(MaterialCount::<B>)
            .save_format(&[
                // the factoriser (one shared 768 x hidden block) is added into every king bucket's columns
                SavedFormat::id("l0w")
                    .transform(move |store, weights| {
                        let factoriser = store.get("l0f").values.f32().repeat(kb_count);
                        weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                    })
                    .round()
                    .quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(loss!())
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                let l0f = builder.new_weights("l0f", Shape::new(hidden, 768), InitSettings::Zeroed);
                let expanded_factoriser = l0f.repeat(kb_count);
                let mut l0 = builder.new_affine("l0", 768 * kb_count, hidden);
                l0.weights = l0.weights + expanded_factoriser;
                let l1 = builder.new_affine("l1", 2 * hidden, B);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                l1.forward(stm_hidden.concat(ntm_hidden)).select(output_buckets)
            });
        // the merged weights must stay inside the quantisation range, so clip both blocks harder
        let stricter = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
        trainer.optimiser.set_params_for_weight("l0w", stricter);
        trainer.optimiser.set_params_for_weight("l0f", stricter);
        finish!(trainer, eval_mode, data, a, net_id, scale, wdl_blend, superbatches, batches);
        return;
    }

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(Chess768)
        .output_buckets(MaterialCount::<B>)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            // [bucket][2 * hidden]: one row per bucket, as the engine reads it
            SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        .loss_fn(loss!())
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0 = builder.new_affine("l0", 768, hidden);
            let l1 = builder.new_affine("l1", 2 * hidden, B);
            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            l1.forward(stm_hidden.concat(ntm_hidden)).select(output_buckets)
        });

    finish!(trainer, eval_mode, data, a, net_id, scale, wdl_blend, superbatches, batches);
}
