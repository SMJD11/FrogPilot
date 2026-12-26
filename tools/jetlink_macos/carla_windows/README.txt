ES 350 TESTS   /   CARLA ONLY

Paired continuous drive (CARLA Connect only)

Leave CARLA and CARLA-Connect.exe open on Windows and Auto Lexus.command
open on the Mac. Select 14 alone in the Mac menu. The route extends while
driving. The first two seconds of a rolling launch are setup. The model
receives no forced launch after that handoff. Traffic Manager drives NPCs
only. A safety stop, road end, unavailable scene or failed restart is
recorded separately and the session tries the next leg. Press Q in the
viewer to cancel the session. A connection loss interrupts the drive.
See the Mac README for controls, signals, recovery and telemetry.

Manual test suite (cases 1 through 7)

For Cheddar driving with A2 advice use Lexus Tests.cmd in this folder.
For the older map-guided comparison use FrogPilot CARLA.exe.

1. Start CARLA, wait for the map, and close other clients.
2. Open Start CARLA.command on the Mac. Use a private wired network.
3. On Windows run Lexus Tests.cmd. Pick your CARLA version and enter the
   Mac address/code. Choose cases and camera resolution in the Mac terminal.
   Enter runs all seven. Type 2 3 for left and right. Enter selects light
   cameras. At the next menu request more cases or Q to end. The client
   waits up to 15 minutes. During a drive, Q in the Windows viewer aborts
   the queue and C toggles the view. Ctrl+C on the Mac disconnects.
4. Check ES350 / CHEDDAR and NO MAP STEER in the viewer. The Mac replays
   prompt checks between cases. Leave both windows open. It can take a while.
5. See lexus-*.jsonl on both machines. The Windows steering-*.csv logs frames.
   The Mac also writes turn-check-*.csv when a left/right prompt can be tested.

What this tests
Straight, left, right, left and right with background cars, and a second-exit
roundabout with and without cars. Same map throughout. The graph search needs
a near-circular connected lane with two distinct exits. Town03 has a central
roundabout. A missing maneuver or incompatible simulator is UNAVAILABLE.
Background cars are driven by Traffic Manager with seed 42. Proximity varies.
A traffic case without a car within 25 m does not count as an encounter.
Each case has at most 120 simulated seconds. The test resets model histories.

Control
The map generates prompts, measures progress and off-route error, and ends
the test at the destination. It never supplies a steering target to ES350.
Cheddar runs at each simulated tick, with two seconds of stationary image
history before release. Cheddar supplies both the pursuit point and target
speed subject to the test limits. The controller does not wait for A2.
A2 runs asynchronously. Its predicted bend can send one left/right desire
pulse to Cheddar. A curve could trigger it and a turn could be missed.
The pulse row reports the largest pointwise change vs a neutral Cheddar
inference on the same state. A change alone cannot verify a correct turn.
The test starts from rest. CHEDDAR HOLD means the model did not request
a usable forward path. STALLED reports no motion for 10 simulated seconds.
No launch floor or velocity injection is used. Stop guards use CARLA data
for signal state and close vehicles. A guard is external assistance.

Limits and gaps
The Tesla Model 3 surrogate uses repository ES 350 mass and commanded
steering assumptions (2.8702 m wheelbase, 16:1 ratio, 220 deg, 76 deg/s,
1.55 m/s^2, max 8 m/s, requested acceleration -3.5 to +1.15 m/s^2).
Emergency braking overrides ordinary acceleration requests. Measurements
use simulated front wheel angles times 16, yaw rate times speed, and speed
differences. Five consecutive out-of-envelope samples terminate the case.
A lane margin estimate uses centerline distance, lane width and a 1.865 m
body width. It cannot capture corner sweep. Review all interventions,
saturation, missing predictions, lane events and measured excursions.
ARRIVED indicates route completion only. It is not a safety certification.

The surrogate retains CARLA tires, chassis, actuator dynamics and engine.
It does not model Lexus torque feedback, exact EPS authority, CAN delays,
brake calibration, blind spots, real camera noise or road-user behavior.
The traffic guard is a narrow forward check using simulated actor positions.
It cannot establish intersection clearance or safe gap acceptance.
No pedestrian or adverse-weather coverage is claimed. This experiment
is isolated from the real vehicle. Do not deploy this controller in a car.

------------------------------------------------------------------------

FrogPilot CARLA Model Drive for Windows x64

This version can drive the simulated car. It never connects to a real comma.
Extract the ENTIRE ZIP into a new folder, for example C:\CARLA-Drive.
Keep your CARLA installation. No separate Python, pip, or Go install is needed.
The unsigned Windows launcher runs the included private runtime.

1. Start a fresh CARLA server. Wait for the map. Close other clients that tick
   the simulation. If DirectX Runtime is missing, use Microsoft's installer
   https://www.microsoft.com/en-us/download/details.aspx?id=35
2. On the Mac, open Start CARLA.command. Keep its terminal open.
   Wait for the address/code. Use the same private network, ideally Ethernet.
3. Double-click FrogPilot CARLA.exe on the PC.
   Press Enter for CARLA 1.0 (CarlaUnreal.exe) or type 9 for 0.9.16 (CarlaUE4.exe).
4. Press Enter for MODEL DRIVE. Press Enter again for a route with a right turn,
   type L for a left turn or D to choose a start and destination by spawn ID.
   For an RTX 5060 start with L for lighter cameras, or Enter for full resolution.
   Enter the Mac address/code when prompted, including the slash.
5. Watch the separate viewer. C changes camera. Q exits. The simulator's own
   spectator may remain stationary. Restart the Mac launcher for each run.

What controls the car
The model mode leaves Traffic Manager out of the vehicle loop. A local CARLA
controller sends steering, throttle and brake to the spawned simulated Tesla.
It blends Cheddar and Alpamayo predictions. Cheddar has more influence between
turns and Alpamayo more influence near a turn. The map supplies the chosen
lane and bounds lateral corrections. A launch bias helps the car start moving.
Traffic lights reported by CARLA, destination distance and curve speed constrain
the target. This is an experimental simulation with no obstacle-avoidance
guarantee. Start in an otherwise empty world. A collision or route departure
ends the run. Late or missing predictions brake the car. A disconnect stops
the session and removes the spawned actors. Q stops the session at any time.

The green and gold paths show Cheddar and Alpamayo. Blue is the CARLA lane route.
The white dot is the steering target. The footer reports actual commands.
Cheddar runs independently with camera inputs, state and neutral desire.
A2 gets the route instruction. Their predictions meet in the controller.
The top instruction is current. A2 input shows the prompt of the prediction
used for control. A2 has 72% of the model blend inside 18 m, 32% elsewhere.
The route still picks the branch and constrains the steering target.

Steer change compares the actual command to the same tick without each
model, keeping the route, prior steering and limits fixed. A2 2.00 R means
adding A2 moved steering 0.02 to the right on the -1 to +1 scale. It can
still be steering left overall. Zero can mean agreement or a steering limit.
Cheddar shows the equivalent comparison without Cheddar. These numbers
are separate comparisons and do not add up to the actual command.
steering-*.csv beside the EXE logs commands and signed differences (+ right)
in normalized units. Blank comparisons mean no model command was used.

After Q or arrival, keep the updated Mac launcher open for the turn check.
It tests up to four moving samples within 12 m of or inside a turn. Each
pair starts with the same two previous camera pairs and instructions, then
compares the turn prompt to Follow lane on identical images and ego data.
turn-check-*.csv beside the Mac launcher reports lateral shift at 3 s and
mean path change over 3 s. A positive shift is toward the requested side.
The driven path includes map guidance. It is not an independent reference.
This short replay tests prompt sensitivity. No camera images are saved.

The viewer measures full cycles per real second. 20 fps is real time.
SIM + CAM includes CARLA ticking and both sensors. PACK prepares images.
MAC ROUND TRIP includes transfer and Cheddar. A2 UPLOAD averages extra
image preparation and send time over all frames. A2 inference runs separately.
With the updated Mac, the console should say "A2 camera upload: on demand".
Use light cameras for high SIM + CAM and wired Ethernet for slow transfer.
WAITING FOR A2 is expected for the first two simulated seconds plus inference
and after a maneuver changes. A fresh prediction allows driving to resume.
The route uses the CARLA road graph and upcoming turns as navigation prompts.
There is no live Mapbox call, Windows model installation, or physical USB.
The route search uses directed lane successors without lane changes. A requested
destination may be unreachable. Try another spawn ID or the turn examples.
The default route ends at least 45 m beyond the requested turn. The example
search can try multiple starts. Session duration defaults to 300 simulated
seconds. To customize, in PowerShell run
  & '.\FrogPilot CARLA.exe' --spawn 12 --seconds 600

Other modes
S selects shadow, with Traffic Manager driving. R records a 30-second Traffic
Manager drive. Copy the carla-*.zip recording to the Mac without extracting it
and open Replay CARLA.command. The CSV compares each model with the recorded
future at 0.1s intervals for 3s, with prompts enabled and disabled.
T at the simulator prompt checks the included libraries for both versions
and the controller on synthetic paths, with no simulator connection.

Troubleshooting
If a DLL is missing, check CARLA's Microsoft Visual C++ x64 Redistributable
prerequisite. For connection issues check Mac local network permissions and
allow the Mac process to accept traffic on TCP 45873 on your private LAN.
Do not forward the port. The stream is unencrypted. The input data is about
30 MB/s at 20 fps. Light cameras reduce rendering load, not network traffic.
If interrupted while CARLA is paused, restart the simulator.
The perspective cameras approximate 3X FOV. Optics and sensor response differ.
