//! Runs repeatable camera movements and records frame times, streaming activity and memory use.
use super::{Walk, measure::Timer, overlook, pines};
use anyhow::{Result, ensure};
use bevy::{prelude::*, render::RenderApp};
use bevy_lodlets::LodModelStats;
use std::{fs::File, io::Write, path::Path, time::Instant};

/// Number of frames from the start of one jump or turn to the start of the next.
const HOLD: u32 = 48;
/// Number of frames spent rotating through 180 degrees.
const TURN: u32 = 8;

/// A fixed camera path for comparing performance across runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Replay {
    /// Fly smoothly from the overlook to the pines and return to the overlook.
    Flight,
    /// Stay among the pines and turn 180 degrees at regular intervals.
    Turns,
    /// Switch instantly between the pines and the overlook.
    Jumps,
}

impl Replay {
    fn frames(self) -> u32 {
        match self {
            Self::Flight => 480,
            Self::Turns | Self::Jumps => 10 * HOLD,
        }
    }

    fn pose(self, frame: u32) -> Transform {
        let (a, b) = (overlook(), pines());
        let (round, at) = (frame / HOLD, frame % HOLD);
        match self {
            Self::Flight => {
                let t = frame as f32 / (self.frames() - 1) as f32;
                let mix = 0.5 - 0.5 * (std::f32::consts::TAU * t).cos();
                Transform {
                    translation: a.translation.lerp(b.translation, mix)
                        + Vec3::Y * mix * (1. - mix) * 16.,
                    rotation: a.rotation.slerp(b.rotation, mix),
                    ..default()
                }
            }
            Self::Turns => {
                let turned = round as f32 + (at as f32 / TURN as f32).min(1.);
                let turn = Quat::from_rotation_y(turned * std::f32::consts::PI);
                Transform {
                    rotation: turn * b.rotation,
                    ..b
                }
            }
            Self::Jumps if round.is_multiple_of(2) => b,
            Self::Jumps => a,
        }
    }
}

/// Writes one line per frame, with a column for every step that occurred in any frame. Steps that
/// didn't occur in a frame took no time.
fn save(path: &Path, rows: &[(String, Vec<(String, f64)>)]) -> Result<()> {
    let mut names: Vec<&str> = vec![];
    for (name, _) in rows.iter().flat_map(|(_, steps)| steps) {
        if !names.contains(&name.as_str()) {
            names.push(name);
        }
    }
    let mut file = std::io::BufWriter::new(File::create(path)?);
    write!(
        file,
        "frame,update_ms,gpu_ms,loaded,loaded_bytes,moved_bytes,grown,shrunk,packed,\
         buffer_bytes,triangle_bytes,model_bytes,total_bytes,missing,coarse,jobs,cached_shadows"
    )?;
    for name in &names {
        write!(file, ",{name} ms")?;
    }
    writeln!(file)?;
    for (row, steps) in rows {
        write!(file, "{row}")?;
        for name in &names {
            let time = steps.iter().find(|(own, _)| own == name);
            write!(file, ",{:.4}", time.map_or(0., |own| own.1))?;
        }
        writeln!(file)?;
    }
    Ok(file.flush()?)
}

/// Let the initial view finish loading before calling this. Runs the selected camera path,
/// replaces `path` with a CSV file containing one row per frame and prints summary statistics.
/// Returns an error if timing or file output fails or a frame reports missing or failed
/// geometry.
pub fn run(
    app: &mut App,
    timer: &Timer,
    (device, period): (&wgpu::Device, f32),
    replay: Replay,
    path: &Path,
) -> Result<()> {
    let stats = |app: &App| *app.sub_app(RenderApp).world().resource::<LodModelStats>();
    let mut rows = vec![];
    let mut last = stats(app).streaming;
    let (mut updates, mut gpu) = (vec![], vec![]);
    let (mut most_moved, mut most_loaded, mut peak, mut buffers) = (0, 0, 0, 0);
    let mut moves = [0; 3];
    for frame in 0..replay.frames() {
        let mut walk = app.world_mut().resource_mut::<Walk>();
        walk.survey = None;
        walk.flight = Some(replay.pose(frame));
        timer.forget_steps();
        let start = Instant::now();
        app.update();
        let update = start.elapsed().as_secs_f64() * 1e3;
        let whole = timer.time(device, period)?;
        let cpu = timer.cpu_steps().into_iter();
        let cpu = cpu.map(|(name, time)| (format!("cpu {name}"), time));
        let steps = timer.steps(device, period)?.into_iter();
        let steps = steps.map(|(name, time)| (format!("gpu {name}"), time));
        let steps: Vec<_> = cpu.chain(steps).collect();
        updates.push(update);
        gpu.push(whole);

        let all = stats(app);
        ensure!(
            all.missed == 0 && all.failed == 0,
            "missing geometry at frame {frame}"
        );
        let now = all.streaming;
        let loaded = now.loaded_bytes - last.loaded_bytes;
        let moved = now.moved_bytes - last.moved_bytes;
        let reasons = [
            now.buffers_grown - last.buffers_grown,
            now.buffers_shrunk - last.buffers_shrunk,
            now.buffers_packed - last.buffers_packed,
        ];
        let [grown, shrunk, packed] = reasons;
        let row = format!(
            "{frame},{update:.4},{whole:.4},{},{loaded},{moved},{grown},{shrunk},{packed},\
             {},{},{},{},{},{},{},{}",
            now.loaded - last.loaded,
            now.triangle_buffer_bytes,
            now.triangle_bytes,
            all.resident_bytes,
            all.memory.total(),
            now.pages_missing,
            now.coarse_parts,
            now.jobs,
            all.cached_shadow_views,
        );
        rows.push((row, steps));
        most_moved = most_moved.max(moved);
        most_loaded = most_loaded.max(loaded);
        buffers = buffers.max(now.triangle_buffer_bytes);
        peak = peak.max(all.memory.total());
        for (sum, own) in moves.iter_mut().zip(reasons) {
            *sum += own;
        }
        last = now;
    }
    save(path, &rows)?;

    println!(
        "{replay:?}: most bytes in a frame {most_loaded} loaded, {most_moved} moved, \
         peak {buffers} in page buffers, {peak} in total, [grown, shrunk, packed] {moves:?}"
    );
    for (name, times) in [("Update", &mut updates), ("GPU", &mut gpu)] {
        times.sort_by(f64::total_cmp);
        let p = |q: usize| times[(times.len() * q).div_ceil(100) - 1];
        println!(
            "{replay:?} {name} ms (median, p95, p99, max) {:.3} {:.3} {:.3} {:.3}",
            p(50),
            p(95),
            p(99),
            p(100)
        );
    }
    Ok(())
}
