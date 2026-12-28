# TODO
- need to write up this readme...

# Running
- the debug Cargo profile uses `opt-level=3` by default, so running in debug mode should not be considerably slower than release mode.
- use `cargo dev` to run the custom profile; it has the `shader-hot-reload` flag automatically enabled which allows for runtime shader recompilation.
- use `cargo run --release` to run in release mode.