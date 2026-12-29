"""FrogPilot JetLink integration package.

Keep this package __init__ stdlib-only: manager and jetlinkd import
`openpilot.frogpilot.jetlink.adapter` at startup without pulling in
numpy, capnp, zmq, or tinygrad.
"""
