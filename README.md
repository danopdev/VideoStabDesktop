# videostab

A C++17 video stabilizer using OpenCV for feature tracking, motion estimation,
and frame warping.

## Build

Install a C++ compiler, CMake, the OpenCV development package with H.264
encoding support, and FFmpeg, then run:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

Alternatively, run `./build-release.sh` to build in `build/release`.
Set `BUILD_DIR` to use a different build directory.

OpenCV must include its `core`, `imgcodecs`, `imgproc`, `video`, `videoio`, and
`calib3d` modules, plus H.264 encoding support in its FFmpeg video writer
backend. OpenCV encodes the stabilized frames as H.264; FFmpeg then copies
that video stream and the original audio stream into the final output without
re-encoding them.

On Linux Mint/Ubuntu, install the CLI and optional GTK3 GUI build dependencies
with:

```sh
sudo apt update
sudo apt install build-essential cmake pkg-config libopencv-dev libgtk-3-dev \
  libgdk-pixbuf-2.0-dev libgstreamer1.0-dev gstreamer1.0-gtk3 \
  gstreamer1.0-vaapi ffmpeg
```

CMake builds the CLI (`videostab`), a common static library
(`videostab-common`), and—if GTK3 and GStreamer are found through `pkg-config`—
the GUI (`videostab-gui`). Shared types, display names, and the stabilization
implementation live in `src/common.hpp` and `src/common.cpp`. CLI-only command
line parsing, usage text, terminal progress rendering, and `main()` live in
`src/main.cpp`.

The GUI calls the shared `videostab::stabilize` function directly on a worker
thread; it does not launch or depend on the CLI executable. Its parameters are
grouped in `videostab::StabilizeParams` (input, optional output, optional mask,
mode, engine, and OpenCV method), and it accepts an optional progress callback.

When run from a terminal, the CLI displays text progress bars for motion
analysis, frame rendering, and final muxing. Progress output is kept off
non-terminal stderr, so scripts and the GUI do not receive terminal control
characters.

## Run

```sh
./build/videostab input.mp4 -mode Still -o stabilized.mp4
```

To compare all engines and OpenCV methods without a mask, first run
`./build-release.sh`, then:

```sh
./run-all.sh input.mp4 Padding
```

Outputs are written beside the input as
`<name>-<mode>-<engine>[-<method>].mp4`. Existing outputs receive a numeric
suffix. The script runs every combination even if one fails and exits nonzero
if any run fails. Set `BUILD_DIR` if the release executable is elsewhere.

Launch the graphical application with:

```sh
./build/videostab-gui
```

The GUI initially shows the original preview at full size. Video playback uses
GStreamer, allowing available hardware decoders to be selected automatically;
the VA-API decoder package enables Intel graphics acceleration where supported.
OpenCV loads the first frame for mask editing and stabilizes the video; it does
not decode preview playback. The mask is only used for stabilization and is
never overlaid on the main preview. **Mask** opens the separate first-frame
mask editor, which can load, save, and clear the mask. Left-drag includes
regions; right-drag excludes them. Mask edits autosave beside the input as
`<name>-mask.png`.

The video labels appear above their previews. The main controls are arranged on
one line: **Open**, stabilization mode, motion engine, OpenCV method, **Mask**, **Stabilize**,
**Cancel** (shown while processing), **Mute**, and **Save** (right-aligned).
The OpenCV method selector is shown only for OpenCV. Mask is available for
OpenCV and FilmCraft, but hidden and not applied for FFmpeg.
**Cancel** stops stabilization and discards the incomplete output. The **Mute**
checkbox disables preview audio.
Stabilize writes its result to a temporary directory. **Save** opens a file
chooser and proposes the CLI-style
`<name>-<mode><extension>` filename, adding a zero-padded numeric suffix when
that name already exists. The preview selector can show the original,
stabilized result, both side by side, or both stacked. A frame scrubber and
progress indicator are also provided. For FFmpeg, detection occupies 0–50%
and transformation 50–100%; if the frame count is unavailable, progress is
indeterminate. After stabilization, both previews seek
to the middle of the clip so the initial comparison shows a corrected frame;
the first frame itself remains unchanged by design.

Optionally provide a grayscale mask image (same dimensions as the video):

```sh
./build/videostab input.mp4 -mask motion-mask.png -mode Still
```

White/nonzero mask pixels are included in motion analysis; black pixels are
ignored. The mask affects motion estimation only, not the rendered image.
In the GUI, **Clear** disables masking, so the full frame is used for motion
analysis.

The default mode is `Padding`. If `-o` is omitted, the output is written next
to the input, using its filename with the mode appended before the original
extension (for example, `clip-still.mp4`). Existing files are never
overwritten; a collision gets a zero-padded numeric suffix such as
`clip-still-001.mp4`. The same collision behavior applies when an explicit
output path already exists.

Available modes:

- `Still`: correct each frame's accumulated translation and rotation relative
  to the first frame.
- `Padding`: distribute the total accumulated horizontal and vertical motion
  evenly across the frame sequence.
- `PaddingX`: distribute horizontal motion; align each frame with the preceding
  corrected frame vertically.
- `PaddingY`: distribute vertical motion; align each frame with the preceding
  corrected frame horizontally.

The first frame defines the reference pose and receives no stabilization
correction. A single crop zoom, calculated from the transformed frame corners
across the whole clip, is applied consistently to every frame. Per-frame
motion is estimated as a composed camera path.

Motion tracking uses subpixel-refined corners, pyramidal forward/backward
optical flow, and RANSAC. Frames with too few consistent tracks or implausible
motion are rejected rather than silently producing an unreliable output.
The OpenCV estimator tracks up to 400 corners (10 px minimum spacing) with a
25×25 Lucas–Kanade window, three pyramid levels, and 20 iterations. It keeps
forward/backward consistency checks and the 2.5 px RANSAC threshold, with a
2,000-iteration cap, 0.99 confidence, and five refinement iterations.

## Motion engines

The default motion engine is `OpenCV`. To choose an estimator:

```sh
./build/videostab input.mp4 -mode Padding -engine FilmCraft
```

- `OpenCV` offers selectable motion estimators, described below.
- `FilmCraft` uses a downsampled grayscale SAD block search with subpixel
  refinement. Like the translation-search approach used in FilmCraft, it
  estimates translation only; it cannot correct rotation or scale. It feeds
  the same four custom path modes as OpenCV.
- `FFmpeg` uses a two-pass `vidstabdetect`/`vidstabtransform` pipeline with its internal
  motion and smoothing models. `Still` uses stronger smoothing and no zoom,
  while `Padding`, `PaddingX`, and `PaddingY` use automatic smoothing and a
  small zoom/crop. FFmpeg stabilization does not support the custom OpenCV
  stabilization mask. Intermediate vidstab files are kept in the system temp
  directory.

The FilmCraft-style estimator is an independent implementation of the
downsampled block-matching approach described in
[CapCraft's stabilizer](https://github.com/artcraft-android/capcraft-android/blob/main/src/crates/capcraft-android/src/stabilize.rs).
FFmpeg's [vidstab filters](https://ffmpeg.org/ffmpeg-filters.html#vidstabdetect)
estimate local motion measurements and smooth them internally; this app
defers that estimator until its per-frame path can be integrated without
changing the custom mode behavior.

### OpenCV methods

Select the method in the GUI or with `-method` in the CLI, for example:

```sh
./build/videostab input.mp4 -engine OpenCV -method homography
```

- `similarity`: feature tracking and RANSAC estimate translation,
  rotation and uniform scale.
- `homography`: feature tracking and RANSAC estimate a projective transform.
  Perspective warping and projective crop calculation preserve that transform;
  strong perspective changes or parallax can still distort the image.
- `phase-similarity`: phase correlation initializes feature tracking, followed
  by the same RANSAC similarity estimation.
- `phase` (default): phase correlation estimates translation only.

All four use the existing adjacent-frame camera path and stabilization modes.
The phase methods apply the motion mask before correlation and reject weak
correlation or shifts over 25% of either frame dimension. Unlike
TimeLapseDesktop, phase-only motion is accumulated frame-to-frame rather than
measured against the first frame. The method selector is disabled for other
engines; `-method` is only accepted with OpenCV.
