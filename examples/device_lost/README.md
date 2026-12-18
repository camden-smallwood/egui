Destroys the GPU device while the app runs, and checks that eframe makes a new one and the app
keeps going: the same pixels before and after, in the main window and in a second window.

It does that twice, then closes itself. It exits with a non-zero code if anything went wrong.

```sh
cargo run -p device_lost --release
```
