[bevy_egui](https://github.com/vladbat00/bevy_egui) 0.43.2, MIT.

Studio uses the same local wgpu 31 port as Procgena (revision 8fa0f8f).
The published crate targets a different Bevy release. This copy includes
the library and license, pins the Bevy crates to the workspace's fork, and
leaves the wgpu patches to the root manifest. The port converts physical
cursor events into logical coordinates in src/input.rs.
