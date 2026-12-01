# sandevestan

A real-time webcam afterimage effect that runs in the browser. Hold up both hands to draw a frame. Inside the frame you're cut out from the background and leave a trail of rainbow afterimages as you move.

Everything runs on-device with [MediaPipe Tasks](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) (hand tracking + selfie segmentation) and a 2D canvas. There's no build step and no backend.

## Run locally

```bash
python3 -m http.server 8173 --directory public
```

Then open http://localhost:8173. Browsers allow camera access on `localhost` or over HTTPS only.

## Deploy

It's a static site. The only folder to publish is `public/`.

**Cloudflare Pages.** Create a project from this repo. Set the framework preset to *None*, leave the build command empty, and set the output directory to `public`.

**Render.** Create a *Blueprint* from this repo, and `render.yaml` configures it. Or create a *Static Site* manually with an empty build command and the publish directory set to `public`.

Both hosts serve over HTTPS, which the camera requires.

## Modes

| Mode   | How it works |
| ------ | ------------ |
| Frame  | Open both hands to draw a frame. Close both into fists to lock it in place. Snap your fingers to release it. |
| Snap   | Snap your fingers to turn the effect on across the whole picture. Snap again to turn it off. |
| Always | The effect is always on, across the whole picture. |

Space also counts as a snap, which is handy for video files or if a snap isn't picked up.

**Switching modes by hand:** pinch your thumb and index finger together and hold. Drag left or right to pick Frame, Snap or Always (the HUD's mode bar shows the selection), then let go to switch.

## Controls

| Control  | What it does |
| -------- | ------------ |
| Trail    | How many afterimages follow you |
| Backdrop | Anime (the room washed green, the default), solid green, black void, or your real room |
| Mode     | Frame, Snap or Always (see above) |
| Record   | Records a clip of the output (MP4 where supported, else WebM; max 60 s) |
| Camera   | Saves a PNG snapshot |
| HUD      | Turns the cyberpunk HUD frame on or off (it shows in recordings and snapshots) |
| Film     | Loads a video file instead of the webcam (also on the start screen) |
