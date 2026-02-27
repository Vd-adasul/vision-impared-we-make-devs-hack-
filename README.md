# Vision Guide (Lightweight)

This folder contains a lightweight Vision Agents app for visually impaired assistance using:
- YOLOv8 (`yolov8n.pt`) for obstacle/object detection
- Gemini `gemini-2.5-flash` for assistant reasoning and scene context
- Security-style familiar face matching (uses `face_recognition` when available, otherwise OpenCV fallback)
- Indoor graph navigation for campus/home maps
- Optional Google Directions API for outdoor walking routes
- Suspicious-activity capture/report helpers for safety workflows

## Files
- `vision_agent.py`: main agent entrypoint
- `vision_processor.py`: lightweight camera processor (YOLO + face memory)
- `indoor_navigation.py`: graph routing for home/campus
- `instructions.md`: calm, concise guide behavior

## Setup
1. Ensure `.env` has these values:
   - `GEMINI_API_KEY` or `GOOGLE_API_KEY`
   - `DEEPGRAM_API_KEY`
   - `ELEVENLABS_API_KEY`
   - `STREAM_API_KEY`
   - `STREAM_API_SECRET`
   - `GOOGLE_MAPS_API_KEY` (for outdoor directions)
2. Install:
   - `uv sync`
3. Run:
   - `uv run vision_agent.py run`
4. Optional demo media tuning (if browser video errors appear):
   - `DEMO_VIDEO_ENCODER=vp8`
   - `DEMO_VIDEO_BITRATE=2500000`
   - `DEMO_VIDEO_WIDTH=1280`
   - `DEMO_VIDEO_HEIGHT=720`

## Key function tools
- `route_indoor(profile, start, destination)`
- `nearest_indoor_node(profile, x, y)`
- `set_indoor_graph(profile, graph_json)`
- `get_obstacle_warnings()`
- `locate_object(object_name)`
- `get_navigation_safety_brief()`
- `remember_my_face(name)`
- `get_known_faces()`
- `read_scene_context(prompt)`
- `get_outdoor_walking_directions(origin, destination)`
- `get_live_location()`
- `get_walking_directions_from_live_location(destination)`
- `share_live_location(lat, lng, contact_name)`
- `share_current_live_location(contact_name)`
- `trigger_emergency_alert(lat, lng, reason)`
- `trigger_emergency_alert_from_live_location(reason, contact_name)`
- `capture_suspicious_activity(reason)`
- `get_suspicious_activity(limit)`
- `report_suspicious_activity(contact_name, reason, lat, lng)`

## Notes
- Familiar face memory is in-memory for this lightweight build.
- For production persistence, store known face encodings in a database.
- Keep API keys private and rotate them after demos.
- The agent now speaks one startup line on join so audio path is easy to verify.
- If you still cannot hear voice: run without `--no-demo`, unmute browser/tab, and check your call audio output device.
- `.env` values are loaded with override so stale shell env vars do not shadow your project keys.
- Face registration now does an on-demand visible-face scan (not only last tracker state), so phrases like "remember me as Vidhyadhar" work more reliably.
- Live location uses Google Geolocation when available, with IP-based fallback if Geolocation API is not enabled.
