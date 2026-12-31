use std::collections::BTreeMap;
use std::time::{Duration, Instant};

pub(super) struct Stages {
    triangles: usize,
    last: Instant,
    stages: BTreeMap<&'static str, Duration>,
}

impl Stages {
    pub fn new(triangles: usize) -> Self {
        Self {
            triangles,
            last: Instant::now(),
            stages: BTreeMap::new(),
        }
    }

    pub fn mark(&mut self, name: &'static str) {
        let now = Instant::now();
        *self.stages.entry(name).or_default() += now - self.last;
        self.last = now;
    }
}

impl Drop for Stages {
    fn drop(&mut self) {
        if self.triangles >= 4096 && std::env::var_os("MESHOPT_PROFILE").is_some() {
            eprintln!(
                "clusterlod {} {}",
                self.triangles,
                self.stages
                    .iter()
                    .map(|(stage, time)| format!("{stage}={:.3}", time.as_secs_f64() * 1000.))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
    }
}
