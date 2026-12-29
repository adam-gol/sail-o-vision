# sail-o-vision — Design Notes

Architectural decisions and rationale, recorded here so they survive across development contexts.

---

## Camera Hardware

**FLIR M300C** — visible-light HD, 30× optical zoom, gyro-stabilized PTZ, mast-mounted at approximately 73 feet above waterline.

- Visible-light only (no thermal). COCO pretrained weights are a practical starting point for daylight detection. Fine-tuning is relevant primarily for low-light/night operation.
- 30× optical zoom is a meaningful capability advantage. The system architecture actively exploits this via a scan-wide → zoom-to-verify pipeline; do not treat the M300C as a fixed-FOV camera.
- Gyro-stabilized internally; vessel attitude comes from the MSC 10 satellite compass. At 30× zoom, vessel pitch/roll correction matters for horizon sweep accuracy.
- If connected to NMEA 0183, the camera has the capability to track 
    - Radar Cursor Tracking, which is implemented using the NMEA Radar System Data (RSD) sentence.
    - Slew to Waypoint, which uses the NMEA Bearing and Distance to Waypoint, Great Circle (BWC) sentence.
    - Radar Tracking, which uses the NMEA Tracked Target Message (TTM) sentence.
    
    But this may not be necessary with Sail-o-Vision
- Garmin chartplotters can also command the camera (slew-to-cue on AIS, MARPA and waypoint targets), so PTZ authority must be shared. M300C support on the GPSMAP 1223/1623 specifically is to be confirmed with Garmin or the dealer.

---

## Compute Platform

**NVIDIA Jetson Orin Nano Super Dev Kit** — 67 TOPS, ~$150 plus NVMe storage.

Key benchmarks (measured):
- eWaSR at 192×256 input: ~53ms per frame
- YOLOv8s: ~45ms per frame
- cv2 image resize: ~0.7ms (always use cv2, not PIL — PIL resize measured at 73ms, a major bottleneck)
- Two-stage pipeline mean: ~121ms (8.3 FPS) on video file; estimated ~10 FPS on live RTSP feed

Power budget: ~83–98W continuous (M300C draws 41–56W; account for full system, not just compute).

---

## Detection Pipeline

Two-stage scan-and-verify architecture:

**Stage 1 — eWaSR** (obstacle/water/sky segmentation + blob detection with coastline filtering)
- Input: 192×256
- Purpose: wide-FOV scan to detect that *something* non-water is present
- Fine-tuned on KOLOMVERSE validation set using MobileSAM-generated pseudo-ground-truth masks
- Weights: `~/samples/eWaSR/pretrained/ewasr_kolomverse.pth`

**Stage 2 — YOLOv8s_kolomverse** (classification and bounding box on zoomed crops)
- Purpose: identify and classify what Stage 1 detected
- KOLOMVERSE dataset: 186,419 4K images, 5 classes: ship, buoy, fishnet buoy, lighthouse, wind farm

**Next optimization steps:**
- TensorRT optimization of eWaSR and YOLO (`trtexec` available on Jetson)
- RTSP live feed integration
- Own-vessel masking (when boat is built)
- Horizon scan loop for sub-pixel distant targets

---

## State Machine

States: `SCANNING_AHEAD` → `VERIFYING_TARGET` → `ALERT` → (operator acknowledgement) → action state

**Key parameters (all configurable):**
- Confirmation window before ALERT: N=3 hits above threshold in M=5 seconds (suggested starting point)
- Scan interval in ALERT state: ~30 seconds (see single-camera architecture below)
- ONVIF tilt range min/max (read from GetNode on first connect, override in config)
- Camera height above waterline (see range calculation below)

**Tunnel vision / threat queue:**
PTZ is locked on the primary (highest-priority) contact in ALERT state. The threat queue is sorted by TCPA and re-ranked continuously. Operator acknowledgement gates escalation to an action state — it does not gate re-ranking. If a new contact climbs above the current primary in TCPA priority, the system re-evaluates PTZ lock automatically without waiting for operator input.

---

## Single-Camera Architecture (Phase 1)

The M300C is the only camera. A second wide-FOV camera is deferred to Phase 2.

**In ALERT state**, the camera uses time-sliced scanning: periodic scan breaks (configurable, ~30 seconds) to update the threat queue, then returns to the locked target.

**Residual risk:** Close-in, no-AIS, no-radar contacts (debris, whales, kayaks) are not covered while the M300C is locked on a distant target. This is acceptable because those targets are slow-moving or stationary — they are not fast-developing threats on a 30-second scan cycle timescale. The close-in fast-developing threat that would be missed by this gap (a powered vessel at close range) will almost always have either an AIS signal or a radar return, removing it from the residual risk category.

**Phase 2 option:** A cheap fixed wide-FOV IP camera (~$80–100, RTSP) feeding eWaSR continuously as a tripwire layer. Does not need M300C image quality — its only job is to answer "is something non-water present?" and hand off to the M300C for verification.

---

## Contact Priority Levels

| Priority | Camera | Radar | AIS | Action |
|----------|--------|-------|-----|--------|
| 1a | High-confidence detection | No | No | Unknown object (debris, whale, unlit vessel). Immediate PTZ zoom-and-verify. |
| 1b | Low-confidence detection | No | No | Uncertain detection, no corroboration. Queue for next PTZ slot. |
| 2 | Detection | Yes | No | Radar return, no AIS — fishing vessel, small craft, AIS-dark. PTZ zoom for visual ID. |
| 3 | Detection | Yes | Yes | Fully identified contact. PTZ zoom opportunistic — confirm vessel type, visual on close traffic. |

**Radar availability:** the Radar column has three states: contact, no contact, and *unavailable*. With no radar source running, every camera-only contact has unknown radar status. Do not treat that as "No": Priority 2 cannot be assigned, and camera-only contacts are ranked by estimated range and bearing drift. See Radar Target Source below.

---

## Radar Target Source

The radar is a Garmin GMR Fantom 18x. The radar input must accept targets from either source below, or none.

| Source | Status |
|---|---|
| PGN 128520 from the GPSMAP | **Unconfirmed.** Not in the 12x3/16x3 manual's PGN table (January 2025). The GPSMAP 1223 change history through 45.01 (September 2026) does not mention it either. The manual also lists no NMEA 0183 TTM output. |
| Mayara server, reading the radar over Ethernet | Lists the Fantom 18 and does its own ARPA tracking with CPA/TCPA. Garmin support is implemented but awaiting real-hardware validation. |

**To settle PGN 128520:** ask Garmin directly; request PGN 126464 (PGN list) from a real unit; then log the bus while tracking a real MARPA target.

**Mayara on the Jetson:** the ARM64 release is a statically linked binary, so it does not depend on JetPack libraries. It needs a wired address in Garmin's 172.16.0.0/12 range (see the IP plan in README.md), and true heading and position, which sail-o-vision supplies (see below). Sail-o-vision reads targets only; radar control stays with the chartplotters. CPU load alongside the vision pipeline has not been measured.

**Navigation feed to Mayara:** Mayara cannot read NMEA 2000, but it accepts NMEA 0183 over UDP. Sail-o-vision sends it HDT (true heading) and RMC (position, course, speed) on `127.0.0.1:10110`. If PGN 127250 gives magnetic heading, apply the variation from PGN 127258 first. Mayara discards values that stop updating, so send continuously, and stop sending if the N2K source goes stale rather than repeating old values. Not yet written.

---

## Range Calculation for Camera-Only Contacts

For contacts with no radar and no AIS, range is estimated from masthead geometry:

```
range = h_eff / tan(θ)
```

Where:
- `h_eff` = effective camera height above waterline = `h * cos(roll)`
- `h` = configured camera height above waterline (meters) — measure at normal load waterline
- `roll` = vessel roll angle from PGN 127257 (MSC 10). Update rate and accuracy to be confirmed; the MSC 10 manual does not state them. The DST810 can also send attitude, but this is off by default. If enabled, select by N2K source address
- `θ` = ONVIF PTZ tilt angle below horizontal (degrees), from GetStatus

**ONVIF tilt mapping:** GetStatus returns normalized floats in [-1, 1], not degrees. Map to degrees using GetNode min/max limits read from device capabilities on first connect. Cache on startup; do not re-query per frame.

**Guard:** If `θ < 0.5°` (near-horizontal), return `None` and inject at a nominal range rather than returning a spurious large value.

**Configurable parameters:**
```yaml
camera:
  height_above_waterline_m: 22.25   # ~73 feet; measure at normal load waterline
  onvif_tilt_min_deg: -90.0         # override after reading from GetNode
  onvif_tilt_max_deg: 90.0
  onvif_pan_min_deg: -180.0
  onvif_pan_max_deg: 180.0
  onvif_tilt_normalized_min: -1.0
  onvif_tilt_normalized_max: 1.0
  range_min_tilt_deg: 0.5           # below this, range estimate unreliable
```

**Known error sources:**
- Freeboard: formula assumes target sits at waterline. For vessels with significant freeboard, computed range is slightly longer than true waterline range (conservative — safe direction).
- Atmospheric refraction: standard coefficient ~7% of geometric dip. At 2–3 NM produces ~3–5% range error (conservative direction).
- Roll correction on a catamaran: negligible in practice (cos(2°) ≈ 0.9994), but implemented correctly for monohull generality.

---

## Synthetic AIS Contact Injection

Confirmed contacts are injected onto the N2K bus as synthetic AIS entries so they appear on the Garmin GPSMAP charts.

**PGN path:**
- Position: PGN 129039 (Class B Position Report)
- Label: PGN 129809 (Class B CS Static Report Part A) — vessel name field
- PGN 129810 (Class B CS Static Report Part B) — optional, can be sent with dummy values

**Naming convention:** Use descriptive names in the vessel name field so the chartplotter displays a labeled contact rather than an unnamed dot. Examples: `"SOV: DEBRIS"`, `"SOV: WHALE"`, `"SOV: VESSEL"`.

**MMSI range:** TBD — pending bench test. 999xxxxxx (ITU AtoN block) may be filtered by Garmin firmware. Test with an arbitrary number (e.g. 123456789) first, with the VHF 400 disconnected, to confirm the GPSMAP plots it, then select a semantically appropriate range. Avoid 970/972/974/99x blocks.

**VHF 400 transponder:** The AIS transponder is built into the Garmin Signal VHF 400. Its manual lists the AIS PGNs (129038/129039/129040/129041/129794/129809/129810) as Transmit only. Its Receive list contains only network housekeeping, alert configuration (126986) and heading (127250). By documentation, synthetic contacts on the bus are ignored and will not be re-broadcast. Confirm by bench test before use.

**Self-echo:** Synthetic contacts are visible to every listener on the bus, including sail-o-vision's own AIS input and Signal K if one is installed. Sail-o-vision must drop its own synthetic MMSIs on receive. Otherwise a camera-only contact would appear to have AIS and be downgraded to Priority 3.

**GPSMAP receives:** PGNs 129038, 129039, 129040, 129794, 129809 and 129810 are listed as Receive in the 12x3/16x3 manual. 129041 (AtoN) is not listed.

---

## Alert Path — PGN 126983

The GPSMAP 12x3/16x3 manual lists PGN 126983 (Alert), 126985 (Alert Text), 126987 and 126988 as received, and 126984 (Alert Response) as transmitted. How the plotter displays and sounds an external alert, including `Emergency Alarm` types, needs a bench test.

sail-o-vision encodes and transmits PGN 126983 directly onto the N2K bus via the same CAN interface used for all other N2K I/O.

**Fallback:** if the GPSMAP shows external alerts but does not sound them, a Digital Yacht NavAlarm on the N2K bus provides an audible alarm from the same PGN 126983.

---

## N2K Integration

sail-o-vision is a node on the N2K bus, connected through the Jetson's own CAN controller (header J17) and an isolated transceiver. No NMEA 0183 conversion layer and no Signal K server in the data path. Wiring, setup and rollout steps are in README.md.

**Why direct CAN:** it removes a separate gateway and its latency. Linux exposes the bus as a network interface (`can0`, SocketCAN), which several programs on the Jetson can share.

**Fallback:** a commercial gateway (e.g. Actisense NGT-1 USB, Actisense W2K-1, or Yacht Devices YDWG-02). Keep all N2K I/O behind one small interface in the code so either can be used.

**Software:** the Python [`nmea2000`](https://pypi.org/project/nmea2000/) library supports SocketCAN (through python-can) and the gateways, but needs Python 3.11+. JetPack 6 has 3.10, so this depends on the JetPack 7 upgrade or a separate Python environment.

**Bus behaviour:** to transmit, sail-o-vision must claim its own N2K address and answer the standard ISO requests. Some gateways would otherwise handle this. Check whether the chosen library does so before writing it by hand.

**Inputs (RX):**
- PGN 129038 / 129039 — AIS Class A/B position reports (from VHF 400)
- PGN 128520 — Radar Tracked Target Data (**unconfirmed** on GPSMAP; see Radar Target Source)
- PGN 127250 — Vessel Heading (from MSC 10)
- PGN 129025 — Position, Rapid Update (own vessel)
- PGN 127257 — Attitude, pitch/roll/yaw (from MSC 10)
- PGN 127252 — Heave (from MSC 10)

**Outputs (TX):**
- PGN 129039 — Synthetic Class B position report (confirmed contacts)
- PGN 129809 / 129810 — Vessel name label for chart display
- PGN 126983 — Alert (chartplotter alarm)

Sail-o-vision must never transmit steering or navigation PGNs. A Reactor 40 autopilot is on the same bus.

All contacts converted to absolute bearings using own-vessel heading for PTZ slew targeting.

**Signal K (optional add-on):** not part of the core design. It is worth adding only for OpenCPN, a shore dashboard, or whole-boat logging. If it is added:
- Sail-o-vision can publish detections to it (`safehelm.virtual`) as a secondary output.
- On the Jetson it can share `can0`. On another machine it needs its own N2K connection.
- Its N2K output must exclude the AIS PGNs (129038/129039/129040/129041/129809/129810), so that contacts are not duplicated on the bus.

---

## Simulator

Happytimesoft ONVIF simulator: validates state machine transitions and ONVIF command flow but uses static video — cannot test the zoom-verify loop.

**Planned extension (Dragon's Lair approach):** Extend the mock ONVIF server in `simulate_operations.py` to respond to AbsoluteMove commands by switching to a different video clip, with GetStatus returning the commanded position. This closes the zoom-verify-confirm round trip in simulation and validates state machine correctness, ONVIF sequencing, and CPA→PTZ slew timing before the M300C is in hand.

---

## References

- [Garmin GPSMAP 7x3/9x3/12x3/16x3 NMEA 2000 PGN list](https://www8.garmin.com/manuals/webhelp/GUID-BF2FF273-008A-482A-A96F-362ADA8996BA/EN-US/GUID-0C4B3FAB-3E41-438C-B31E-9B5489790913.html)
- [Garmin GPSMAP 1223 change history](https://www8.garmin.com/support/ch.jsp?product=010-02367-00)
- [Garmin Signal VHF 400/220 installation instructions](https://www8.garmin.com/manuals/webhelp/GUID-60E76EAD-A560-449E-A528-6C89D9026DB3/EN-US/Signal_VHF_400_220_Install_EN-US.pdf)
- [Garmin MSC 10 installation instructions](https://static.garmin.com/pumac/MSC_10_Installation_EN-US.pdf)
- [Garmin third-party camera integration guide](https://static.garmin.com/pumac/Third-Party_Camera_Integration_Guide_EN.pdf)
- [Mayara server](https://github.com/MarineYachtRadar/mayara-server)
- MODS benchmark (Bovcon et al., T-ITS 2021): correct evaluation framework for the two-stage pipeline; use class-agnostic recall within danger zone as primary metric, not mAP50
- MaCVi workshop annual maritime detection benchmarks: macvi.org
- KOLOMVERSE dataset: 186,419 4K images, 5 classes