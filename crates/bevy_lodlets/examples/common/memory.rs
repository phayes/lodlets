//! Command-line options for limiting GPU memory use in interactive examples.
use bevy_lodlets::LodBudget;

#[derive(clap::Args)]
pub struct MemoryArgs {
    /// Set the shared GPU memory limit in MiB, including lighting. Values below 256 are
    /// raised to 256. Omit this option for no limit.
    #[arg(long)]
    budget_mib: Option<u64>,
}

impl MemoryArgs {
    /// Returns the limit in bytes, or `None` for no limit. Prints a notice when raising
    /// the limit to 256 MiB.
    pub fn bytes(&self) -> Option<u64> {
        let asked = self.budget_mib?.saturating_mul(1 << 20);
        if asked < LodBudget::LEAST_MEMORY {
            eprintln!(
                "--budget-mib {} is too small. Using {} MiB, the minimum.",
                asked >> 20,
                LodBudget::LEAST_MEMORY >> 20
            );
        }
        Some(asked.max(LodBudget::LEAST_MEMORY))
    }
}
