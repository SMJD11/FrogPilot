# Jetlink Alpamayo for Apple silicon

This local Mac build extends Jetlink 0.11.2 with a USB-only Alpamayo channel. FrogPilot runs the selected Tinygrad small model. The Mac returns shadow predictions for inspection. These predictions have no steering or speed authority. The build uses the existing Alpamayo installation on this Mac and needs access to Documents.

## First connection

1. Run the matching FrogPilot branch on a separately powered comma. While parked, select **Not Too Shabby** or another Tinygrad v7–v10 model in The Pond. Confirm the model is installed.
2. Under **JetLink & Alpamayo → Connection Mode**, select **Mac · Alpamayo USB**. Leave the speed preset at A2 for the initial test. Reboot the comma once after first enabling USB if the port has not switched.
3. Quit the stock Jetlink app, including its menu bar process. Open **Jetlink Alpamayo.app** and keep the Mac awake. Allow Documents access if macOS asks. Use a USB 3 data cable to the comma's Jetlink port. No separate Python command, Mac IP, TCP listener or external ONNX download is needed.
4. The bottom bar shows the MLX load and readiness. Jetlink's ordinary model list is for the ONNX path. While parked, the comma sends only a handshake and periodic pings. A ready message verifies the worker loaded.
5. In a bench replay with modeld running, check for a latency and fresh frame count in The Pond. Set a destination using FrogPilot's existing Mapbox setup. A recent upcoming maneuver should appear as text. No route, expired instructions, or a maneuver beyond 250 m produces “Follow lane”. Only the upcoming instruction is sent, along with the two camera images, timestamps and ego history. No map or route tensor is added to the small model.
6. To stop, select **Off** while parked and quit the Mac app. Leaving this USB mode disables the separate TCP client. The stock Mac and iOS apps still use their original connection modes.

## Runtime and build

The bundle includes worker.py. It uses these existing files under ~/Documents/alpamayo_mac_test. The external server module also contains local paths to its evaluation and ANE assets. Keep that checkout, virtual environment and weights installed.

- alpamayo1.5/mlx_venv/bin/python
- alpamayo2-edge/scripts/run_alpamayo_jetlink_server.py
- checkpoints/Alpamayo2-Edge-MLX-bf16

With Xcode on Apple silicon macOS 15 or later, from the FrogPilot root, choose an empty destination directory.

```bash
tools/jetlink_macos/build.sh /path/to/output
```

The script checks out the pinned upstream revision, applies jetlink.patch, builds the committed Xcode project and signs the app ad hoc for local use. Set JETLINK_SOURCE to a local upstream git checkout containing the pinned revision to reuse it. The output prints the staging source and DerivedData paths. The app uses its own bundle ID, log and cache directories. It has no release update feed.

## Verification

```bash
python -B -m pytest --import-mode=append frogpilot/jetlink/tests
PYTHON=python3 tools/jetlink_macos/smoke.sh /path/to/staged/jetlink /path/to/DerivedData
```

The smoke test needs Python with NumPy and loads the real model in the Mac worker. It substitutes pipes for the physical endpoints. The Python Jetlink client and Swift USBTransport exchange Jetlink v3 messages 112 and 113, each containing one ALPM v1 packet. A ping initializes the worker through a private socketpair. Two synthetic requests exercise the navigation and follow-lane paths. The test checks the frame identity, length and finite values of 64 trajectory points. This does not measure navigation accuracy or validate a physical cable, camera alignment, on-device timing or vehicle behavior.

## Windows CARLA Model Drive

### CARLA Connect

The paired simulator uses `Auto Lexus.command` and the one-time Windows launcher `CARLA-Connect.exe`. Keep both consoles open during testing. This installation pins the Mac and restricts registration to the configured PC address. The first client secret is generated on Windows. The Mac remembers its digest. The launcher verifies the certificate, Ed25519 release signature, monotonic version and bundle hashes. It builds a clean session from cached bundles, tests both CARLA imports and runs controller tests before activation. No Windows service is installed. Retain the private `.auto` folder outside the checkout and never distribute it.

To publish a tested Windows build, run `python3 carla_release.py "$bench/.auto" "$archive" "$mac_ip" "$cache"` with the portable archive and an absolute Go cache path. Publish only reviewed releases. The update server exposes the signed manifest and its two bundles. It never serves the key files. The PC checks for changes on reconnection and between cases. A release change cancels pending cases. Relaunch the Mac console for Mac source changes. The Windows client reconnects while its foreground launcher stays open.

Auto Lexus prompts for the two private LAN addresses unless you set `CARLA_PC_IP` and `CARLA_MAC_IP` in the environment. A change to the pinned certificate, signing key, launcher binary or Mac address requires provisioning a new launcher. The client uses the same scenario numbers as the legacy menu plus 8 for an empty-world 3 m/s rolling-start diagnostic. The queue path is `mac-cases.json` beside the launcher on the Mac. The auto client uses Cheddar's action output for acceleration and curvature. The measured signal and vehicle response are logged separately.

### Continuous CARLA drive

Select **14 alone** in Auto Lexus or submit `{"cases":[14],"light":true}` to the Mac queue. Use the current signed CARLA Connect build. Leave both foreground consoles open. Press **Q** in the Windows viewer or open **Stop Continuous.command** beside Auto Lexus on the Mac. The stop file is consumed at the next frame or before a queued continuous launch. A connection loss interrupts the drive. Reconnect and select 14 again if there is no pending queue file.

The simulation advances at 20 Hz of simulated time even when rendering and inference run slower. There is no frame budget or time cap on a healthy drive. Directed lane segments are appended as the car travels. The map supplies maneuver prompts, stop lines and scoring. CARLA Traffic Manager drives only background cars. The starting scenarios rotate after an intervention or road end, with left and right approaches, traffic, signals and a roundabout where available. Each new leg resets model history. Initialization sets velocity once on a clear road and uses two seconds of setup. Scoring starts at handoff. A leg number change is a reset, never credit for a completed turn.

FrogPilot modules run in the Mac process. Install pycapnp, setproctitle and smbus2 in `.control-libs` beside the Mac launcher for the MLX interpreter. Run `tools/jetlink_macos/test_continuous.py` with that directory and the repository root on PYTHONPATH. Cheddar uses the v10 timing inputs with assumed ES actuator delays. The Mac runs the action-head smoothing, LongControl, clip_curvature and VehicleModel. It repeats the same observation for five control updates per camera frame. A2 can condition Cheddar through a direction pulse from a fresh predicted bend. No pulse means no A2 turn input on that frame. Read `case-14-*.jsonl` for sampled speed, signal, controller state, A2 frame, prompt and pulse effects. The effect is the maximum change in predicted path on the same image and network state. See `lexus-*.jsonl` for leg outcomes. A missing summary means the leg was interrupted.

The CARLA Tesla surrogate uses the ES mass with standard payload and a simplified steering and pedal adapter. The controller uses the posted speed limit when available and keeps the profile limits and hazard brakes. A close vehicle, collision, bad frame, persistent measured limit violation or departure over 3 m can end a leg. Braking at a red or yellow signal can come from the simulator guard. A sustained hold through at least three seconds of green followed by yellow or red, or 45 simulated seconds stationary without a recognized signal, is logged as failed progress and triggers a new leg. The simulator never launches the car out of that hold. It cannot reproduce the actual steering rack, powertrain, CAN network, camera calibration, on-device timing or full planner. Results apply only to this CARLA setup.

### Springbock comparison

Select **15 alone** in Auto Lexus, or queue `{"cases":[15],"light":true}`. Springbock drives continuously under the same controller, rolling setup and safety guards as 14. Cheddar runs on the same frames in a separate recurrent state. Both receive the same A2 direction pulse. Only the active model feeds the steering and acceleration controller. The comparison banner shows the Cheddar hold or raw acceleration prediction. `case-15-*.jsonl` records Springbock under `action` and Cheddar under `reference.action`, in lateral and longitudinal m/s². Compare `control.stop` with `reference.stop` on the same sample. A release of hold does not establish that the vehicle would have moved. A zero pulse count means there was no A2 turn input during that leg.

`sign_m` is the projected distance to a nearby CARLA stop trigger center. `lead_m` is the nearest car center ahead within 2.2 m of the current heading line. Neither value establishes right of way or a blockage. The separately logged `red` flag is the red/yellow trigger guard. The leg summary `hold_comparison` counts frames below 0.3 m/s, with 1 indicating hold and 0 indicating release for each model. The unguarded category excludes the simulator signal and proximity guards. It can include stop signs, crossing traffic and other reasons to wait. Frame counts describe a single drive, not independent trials. Only the car in control can be scored for the actual stop, restart or turn.

The Mac build uses the Jetlink catalog's December 8 Springbock export, SHA-256 `833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432`. Use `PrepareDriving.swift` linked against JetlinkONNX to split that verified file into `.models/833d8f965c5d` next to the Mac launcher. Create its `cache` subdirectory for the Core ML provider. This run uses FP16 graphs with independently checked digests. The conversion can shift predictions near a decision threshold. Case 15 reuses the same timing inputs as 14 to compare outputs. The clip and stop rules are shared by both. The model-specific tuning and the CARLA pedal response have not been calibrated on a Lexus.

### Earlier manual pairing



Start CARLA on Windows. Open **Run Lexus Suite.command** on the Mac and **Lexus Tests.cmd** on Windows. Pair with the displayed address/code. The Mac queues all seven cases using light cameras. For manual selection from the first case, start with **Start CARLA.command** instead. Both launchers accept additional cases in the Mac terminal after the queue ends. See the [test guide](carla_windows/README.txt) for scoring, prerequisites and limitations.

While the Mac is waiting for another selection, a local tool may submit one JSON object to the session-specific `lexus-*.next.json` path printed by that terminal. For example, `{"cases":[2,3,4,5],"light":true}` runs left and right with and without traffic. Write to a temporary file then rename it to the queue path. The file is consumed once. The client accepts predefined scenario IDs and resolution choices only. No executable updates or shell commands travel over this connection. The Mac receives a case summary after each test. A disconnected session with no summary has no valid result.

The ES 350 experiment follows the current Cheddar pursuit point and speed prediction. A2 runs asynchronously and can send a single left/right desire pulse to Cheddar on a predicted bend. A missing A2 trajectory does not block the Cheddar cycle. The map supplies prompts, destination stopping, departure monitoring and scoring. The surrogate implements selected command limits and records deviations. It does not emulate the Lexus steering rack or establish suitability for driving a real car. The physical USB path stays separate.

### Original guided comparison

Use the [portable Windows instructions](carla_windows/README.txt). The native Go launcher uses a private CPython 3.12 runtime, NumPy, OpenCV and the matching 64-bit CARLA client. Select **Model Drive** to run the simulated car under Cheddar and Alpamayo control. The separate **Shadow** and **Record** modes use Traffic Manager. The CARLA road graph supplies navigation. The driver creates a directed lane route to a spawn index or selects a turn demonstration. Lane changes are outside this planner.

The controller compensates the previous Alpamayo path for elapsed simulation time and pose. It blends pursuit points and predicted speeds with Alpamayo weights of 32% normally and 72% within 18 m of a turn and through the junction. A bounded lateral adjustment follows the model proposals relative to the CARLA route. The target speed includes a launch bias and is capped by curvature, route distance and speed limit. Missing predictions or stale inputs request braking. Collision and route departure terminate the simulation. Test with an otherwise empty map. These are experimental tuning choices for a simulated Tesla. This test exercises neither live Mapbox routing nor a real USB cable.

For this Mac the launcher expects the FrogPilot checkout under ~/Documents/FrogPilot and the runtime described above, plus the local onnx_models/cheddar/driving_supercombo.onnx. Both models run on the Mac. No Jetlink GUI or vehicle is required. The PC sends raw model inputs and simulated pose over a trusted private LAN. The pairing code is single-session access control. Traffic is unencrypted. For each fresh session run Start CARLA.command. The current stream sends Cheddar inputs every tick and additional RGB images when A2 requests them. Legacy clients send about 240 Mbit/s at 20 fps before protocol overhead. Lighter cameras reduce rendering work. The transmitted model inputs stay the same size. Run the local controller tests with a Python environment containing NumPy and OpenCV using `python tools/jetlink_macos/carla_windows/test_pilot.py`.

The CARLA cameras render level perspective views with a nominal 1.55 m camera height and a 1.1 m forward offset. Horizontal FOV uses 2 atan(width / (2 focal_length)) from the AR/OX calibration in common/transformations/camera.py. The wide camera is approximate because the actual lens is a fisheye. Overlay projection assumes level ground. Late Alpamayo paths are transformed into the current ego pose and hidden after two seconds. Offline replay uses JPEG recordings, one prediction per simulated second, and a three-second mean displacement error against recorded Traffic Manager positions. No path is sent as a control command.

To rebuild from the FrogPilot root with Go, Python 3 and Xcode, supply a staged Jetlink source tree and DerivedData from build.sh. The third smoke.sh argument builds the replay executable without starting a test. The Windows build script downloads the pinned runtime archives to its cache and verifies checksums.

```bash
mkdir -p /tmp/carla-bench
tools/jetlink_macos/smoke.sh /path/to/staged/jetlink /path/to/DerivedData /tmp/carla-bench
cp tools/jetlink_macos/*.command /tmp/carla-bench/
python3 tools/jetlink_macos/carla_windows/build_portable.py /tmp/carla-build /tmp/carla-bench/FrogPilot-CARLA-Portable.zip
PYTHONPATH=. ~/Documents/alpamayo_mac_test/alpamayo1.5/mlx_venv/bin/python -B tools/jetlink_macos/test_carla_stream.py /tmp/carla-bench/bridge-smoke
```
