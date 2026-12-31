//! Initial low-motion settings for the interactive examples.
use bevy_lodlets::LodSharpen;
use std::time::Duration;

#[derive(clap::Args)]
pub struct SharpenArgs {
    /// Allow extra GPU time at low screen speeds. Needs a time budget.
    #[arg(long)]
    sharpen: bool,
    /// Maximum extra GPU time as a percentage of --target-ms, from 0 to 100.
    #[arg(long, default_value_t = LodSharpen::default().extra_percent, value_parser = clap::value_parser!(u8).range(0..=100))]
    sharpen_extra_percent: u8,
    /// Milliseconds of low screen motion before Sharpen starts.
    #[arg(long, default_value_t = LodSharpen::default().delay.as_millis() as u32)]
    sharpen_delay_ms: u32,
    /// Target ramp time in milliseconds. GPU pressure can slow or stop refinement.
    #[arg(long, default_value_t = LodSharpen::default().ramp.as_millis() as u32)]
    sharpen_ramp_ms: u32,
}

impl SharpenArgs {
    pub fn settings(&self) -> LodSharpen {
        LodSharpen {
            enabled: self.sharpen,
            extra_percent: self.sharpen_extra_percent,
            delay: Duration::from_millis(self.sharpen_delay_ms.into()),
            ramp: Duration::from_millis(self.sharpen_ramp_ms.into()),
        }
    }
}
