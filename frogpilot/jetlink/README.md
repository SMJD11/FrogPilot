# FrogPilot JetLink + Alpamayo 2 Edge Integration (`NTS-Oct31-JetLink-Alpamayo`)

This branch adds two complementary external-compute capabilities to FrogPilot `NTS-Oct31` **without requiring C++ recompilation** on prebuilt comma 3/3X branches:

1. **Standard JetLink (`v0.9.0`, API v4 / Protocol v3)** — Run 20 Hz openpilot big driving models on a USB 3 connected Mac, Jetson, Linux PC, iPhone/iPad, or Android host using upstream [JetLink](https://github.com/zoompilot/jetlink).
2. **Alpamayo 2 Edge VLA Co-Pilot (`ALPM` v1)** — Stream dual-camera `163k px` (`576×320` Wide + Road, exact 720 SigLIP2 patches) frames, 20-step 10 Hz ego-motion history, and live `navInstruction` prompts asynchronously to an Apple Silicon Mac running our `L4` (`717 ms` / `1.39 Hz` lossless) MLX + CoreML ANE stack.

## Safety Contracts

- **Never swaps models while in control**: `FrogPilotAdapter.engaged()` checks `carControl` (`enabled`, `latActive`, `longActive`), `controlsState` (`enabled`, `active`), AND FrogPilot Always-On Lateral (`frogpilotCarState.alwaysOnLateralEnabled` / `alwaysOnLateralAllowed`).
- **Prebuilt-safe params**: JetLink and Alpamayo keys live as atomic files inside `/data/params/d/` (`store.py`), matching `params.cc` and `jetlink-root.sh` natively with zero `UnknownKeyName` crashes on prebuilt `common/params_pyx.so`.
- **Zero 20 Hz blocking for Alpamayo**: Alpamayo runs on a background thread off `tinygrad_modeld`'s realtime core; NTS (`ModelStateV7`) always continues at 20 Hz for `cameraOdometry`, `laneLines`, `roadEdges`, `leads`, and instant failover.
- **Verified coordinate frame conversion**: Alpamayo FLU (`+X fwd, +Y left, +Z up, +yaw left`) is transformed to openpilot FRD (`+X fwd, +Y right, +Z down, +yaw right`) and SE(2) time-shifted by `dt = now - capture_ts` before resampling onto `ModelConstants.T_IDXS`.
- **Automatic failover**: Any stale (`> 2.0 s`), non-finite, or kinematically implausible Alpamayo response drops instantaneously back to local NTS.

## Quick Start

### 1. Configure on the comma (via The Pond web UI)
Open **The Pond** in your phone/laptop browser → **Settings → JetLink & Alpamayo**:
- For **standard 20 Hz JetLink big models**: set Connection Mode to **USB Computer** or **iPhone / iPad** while parked, connect via USB 3 (power comma separately!), and start the upstream JetLink host app.
- For **Alpamayo 2 Edge on Mac**:
  1. Start with **Shadow / HUD** mode first (NTS drives 100%; Alpamayo logs CoT reasoning & `ADE@3s` divergence vs NTS).
  2. Enter your Mac's IP:port (e.g. `192.168.43.1:8765` on hotspot or your Mac's Tailscale IP) and tap **Test**.
  3. Select preset **`L4`** (`717 ms`, lossless `0.520 m` ADE@3s).

### 2. Start the Alpamayo 2 Edge Server on Mac
```bash
/Users/Safwan/Documents/alpamayo_mac_test/alpamayo1.5/mlx_venv/bin/python \
  /Users/Safwan/Documents/alpamayo_mac_test/alpamayo2-edge/scripts/run_alpamayo_jetlink_server.py \
  --host 0.0.0.0 --port 8765 --preset L4
```
