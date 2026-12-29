# FrogPilot JetLink

This branch runs local FrogPilot models and supports external JetLink models. The combined Mac navigation and co-pilot build is on `NTS-Oct31-Alpa`.

## Selecting models in The Pond

- **Models** uses [FrogPilot Resources v20](https://github.com/FrogAi/FrogPilot-Resources/blob/Versions/model_names_v20.json). The October prebuilt keeps Dark Souls as its bundled default. Crumbly Cheddar is the model [renamed Scarab upstream](https://github.com/commaai/openpilot/pull/39636). Not Too Shabby uses its own single-file v7 download. Other v7 entries use FrogPilot's split files.
- **JetLink → External model** lists the 20 Hz entries in the [JetLink index](https://github.com/zoompilot/jetlink-model-index/blob/main/index/v1.json). The picker requires the device to be offroad. Selecting a model records its commit and ONNX SHA-256. Choosing JetLink default clears the local pick. A newer server-side choice can sync back. Refreshing the list does not select the newest model.
- The index refreshes when opening the picker offroad and during unmetered offroad update checks with JetLink enabled. Each process limits successful refreshes to once per hour. A failed request keeps the cached list. Only the selected big model is requested. Downloaded and ready are distinct states. The external host still needs to build the engine.

The vendored comma client is [JetLink 0.11.2](https://github.com/zoompilot/jetlink/tree/f90e94946dc91846d6de5c09699e79d7d4149f0d), API 4 and protocol 3. It requires a compatible host. An openpilot commit without a matching indexed ONNX cannot be selected just by downloading a compiled Chestnut artifact.

## Apple hosts on the bench

Set the connection mode under **The Pond → JetLink** with the device offroad. This fork uses a private directory under the active params prefix so manager cleanup leaves model picks and mode settings intact. Select the connection, model and charging preferences once on this branch. Settings are isolated from the combined build, so USB shadow settings cannot activate a driving model. IsOffroad remains manager-owned.

- [Mac](https://github.com/zoompilot/jetlink/blob/main/docs/macos-app.md) — select **USB Computer**. Keep Jetlink running on an awake Apple silicon Mac with macOS 15 or later.
- [iPhone or iPad](https://github.com/zoompilot/jetlink/blob/main/docs/iphone-app.md) — select **iPhone / iPad**. The experimental app needs iOS or iPadOS 26.1 or later, Local Network permission, USB 3 support, and an unlocked foreground session.

The iOS network interface must be prepared while parked. An existing interface supports reconnecting onroad. If the device boots directly onroad without the interface, it stays local until the interface can be prepared offroad.

If an active phone connection fails, JetLink attempts to run the local model on that frame. A reconnect can wait in the background. Switching to an external model requires valid control state, disengaged assistance including always-on lateral, and local model warmup. Engagement is temporarily blocked during the switch. Normal cruise and communication fault checks remain active.

The Pond shows the negotiated USB power role and the input limit verified at setup. These do not measure actual charging current. Phone charging is optional. The USB owner requests it only in iPhone mode after confirming offroad status and a successful USB input-current limit operation. Existing charging can continue onroad. This does not control initial USB-C negotiation. If connecting a phone causes a restart, leave JetLink disabled pending diagnosis. See the [JetLink troubleshooting guide](https://github.com/zoompilot/jetlink/blob/main/docs/iphone-app.md#troubleshooting).

Use separate comma power and a USB 3 data cable. The upstream guide covers comma 3X and 4. Check for USB 3 connectivity in the host app, then verify the target and preparation status in The Pond. A ready engine and an active driving model are different states. The native zoompilot indicator and alerts do not all exist on this prebuilt fork.

JetLink attaches to tinygrad_modeld (v7–v10, including NTS). Legacy thneed runners remain local only.

## Bench verification

Run the adapter, phone handover and picker tests from the FrogPilot root with NumPy and pytest. The socket tests use a synthetic peer.

```bash
python -m pytest --import-mode=append frogpilot/jetlink/tests
```
