//! Deterministic controller replay for compare_sharpen.py. No GPU or assets required.
use std::time::Duration;

#[derive(Clone, Copy, Debug)]
struct Settings {
    target_ms: Option<f32>,
    work: f32,
    extra: f32,
    ramp: f32,
}

#[derive(Clone, Copy, Debug)]
struct Draw {
    work: f32,
    step: u8,
    pressure: f32,
}

const INITIAL: Draw = Draw {
    work: 1.,
    step: 0,
    pressure: 0.,
};

#[derive(Default)]
struct Replay {
    baseline: baseline::budget::Controller,
    candidate: candidate::budget::Controller,
    pressure: f32,
    late_seconds: f32,
}

impl Replay {
    /// Feed both controllers the same delayed measurements. Match the fractional
    /// pressure and allow up to 100 ms of readback lag, as in FrameBudget.
    fn advance(
        &mut self,
        case: &str,
        frame: usize,
        settings: Settings,
        sample: Option<(Draw, f32)>,
    ) -> Draw {
        let Settings {
            target_ms,
            work,
            extra,
            mut ramp,
        } = settings;
        let stale = sample.is_some_and(|(draw, _)| draw.pressure != self.pressure);
        let lag = std::mem::take(&mut self.late_seconds);
        if extra > 0. && sample.is_some() && ramp > 0. && ramp < 1. {
            let seconds = Duration::from_secs_f32(1. / (60. * ramp)).as_secs_f32();
            if stale {
                self.late_seconds = (lag + ramp * seconds).min(0.1);
            } else {
                ramp += lag / seconds;
            }
        }

        // Each revision has its own Rust types. Compare float bits before
        // using the matching result to construct subsequent measurements.
        macro_rules! advance {
            ($side:ident) => {{
                use $side::budget::{Budget, Sample, SharpenFrame};
                let budget = Budget {
                    target_ms,
                    ..Budget::default()
                };
                let measurement = sample
                    .filter(|_| !stale)
                    .map(|(draw, milliseconds)| Sample {
                        milliseconds,
                        work: draw.work,
                        step: draw.step,
                    });
                let bonus = (extra > 0.).then_some(SharpenFrame { extra, ramp });
                let t = self
                    .$side
                    .advance_with_sharpen(budget.target(), work, measurement, bonus);
                let bits = (
                    t.target_ms.map(f32::to_bits),
                    t.measured_ms.map(f32::to_bits),
                    t.step,
                    t.sharpen_step.map(f32::to_bits),
                    t.pressure().to_bits(),
                );
                (t, bits)
            }};
        }
        let (before, expected) = advance!(baseline);
        let (after, actual) = advance!(candidate);
        if expected != actual {
            eprintln!("Mismatch in {case}, frame {frame}\n{settings:?}, sample {sample:?}");
            eprintln!("baseline  {before:?} pressure {}", before.pressure());
            eprintln!("candidate {after:?} pressure {}", after.pressure());
            std::process::exit(1);
        }
        self.pressure = before.pressure();
        Draw {
            step: before.step,
            pressure: self.pressure,
            work,
        }
    }
}

fn grid() -> usize {
    let mut count = 0;
    for delay in 1..=8 {
        for extra in [0.00037, 0.05, 1.] {
            for period in 2..=12 {
                for ramp in [1. / 300., 1. / 60., 1. / 15., 1.] {
                    let case =
                        format!("grid delay={delay} extra={extra} period={period} ramp={ramp}");
                    let mut replay = Replay::default();
                    let mut settings = Settings {
                        target_ms: Some(16.),
                        work: 1.,
                        extra: 0.,
                        ramp,
                    };
                    // Warm-up has no measurement and isn't counted as a decision.
                    replay.advance(&case, 0, settings, None);
                    let mut history = vec![INITIAL; delay];
                    for frame in 0..3072 {
                        settings.extra = if frame % period == 0 { 0. } else { extra };
                        let ms = if frame < 192 { 48. } else { 14. };
                        let sample = Some((history[frame], ms));
                        history.push(replay.advance(&case, frame, settings, sample));
                        count += 1;
                    }
                }
            }
        }
    }
    count
}

fn varied() -> usize {
    // One stream across all traces. Draw a cost even when the sample is missing.
    let mut seed = 12_345_678_u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed
    };
    let mut count = 0;
    for case in 0..512 {
        let name = format!("trace {case}");
        let mut replay = Replay::default();
        let mut history = vec![INITIAL; 8];
        let mut settings = Settings {
            target_ms: Some(16.),
            work: 1.,
            extra: 0.,
            ramp: 1. / 60.,
        };
        let mut load = 27.;
        for frame in 0..10_000 {
            if rand() % 113 == 0 {
                settings.target_ms = [
                    Some(0.),
                    None,
                    Some(1.),
                    Some(10.),
                    Some(16.),
                    Some(20.),
                    Some(24.),
                ][(rand() % 7) as usize];
            }
            if rand() % 19 == 0 {
                settings.extra = [0., 0.00037, 0.05, 0.67, 1., 0.][(rand() % 6) as usize];
            }
            if rand() % 241 == 0 {
                settings.ramp = [1., 1. / 300., 1. / 60., 1. / 15., 0.][(rand() % 5) as usize];
            }
            if rand() % 101 == 0 {
                settings.work = [0., 0.2, 1., 2., 5.][(rand() % 5) as usize];
            }
            if rand() % 53 == 0 {
                load = (rand() % 480) as f32 * 0.1;
            }
            let draw = history[frame + ((rand() >> 15) % 8) as usize];
            let present = rand() % 19 != 0;
            let ms = load * (1. - draw.pressure * 0.7) + (rand() % 100) as f32 * 0.01;
            history.push(replay.advance(&name, frame, settings, present.then_some((draw, ms))));
            count += 1;
        }
    }
    count
}

fn main() {
    let grid = grid();
    assert_eq!(grid, 3_244_032);
    println!("Matched {grid} decisions across 1,056 grid cases.");
    let varied = varied();
    assert_eq!(varied, 5_120_000);
    println!("Matched {varied} decisions across 512 varied traces.");
    println!("{} identical decisions in total.", grid + varied);
}
