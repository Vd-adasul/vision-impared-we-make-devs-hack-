from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import re
import urllib.parse
import urllib.request
from typing import Any, Dict

from dotenv import load_dotenv
from google.genai import Client
from google.genai import types
from indoor_navigation import IndoorNavigator
from vision_agents.core import Agent, Runner, User
from vision_agents.core.agents import AgentLauncher
from vision_agents.core.llm.events import LLMErrorEvent as CoreLLMErrorEvent
from vision_agents.core.stt.events import STTTranscriptEvent
from vision_agents.plugins import deepgram, elevenlabs, gemini, getstream
from vision_agents.plugins.gemini import events as gemini_events
from vision_processor import VisionAssistProcessor

# Prefer .env values from this project over stale shell/session variables.
load_dotenv(override=True)

logger = logging.getLogger(__name__)


def _get_env(name: str, fallback: str = "") -> str:
    return os.getenv(name, fallback).strip()


def _maps_api_key() -> str:
    return _get_env("GOOGLE_MAPS_API_KEY")


def _google_maps_directions(origin: str, destination: str) -> Dict[str, Any]:
    api_key = _maps_api_key()
    if not api_key:
        return {"success": False, "message": "GOOGLE_MAPS_API_KEY is missing."}

    params = urllib.parse.urlencode(
        {
            "origin": origin,
            "destination": destination,
            "key": api_key,
            "mode": "walking",
        }
    )
    url = f"https://maps.googleapis.com/maps/api/directions/json?{params}"

    with urllib.request.urlopen(url, timeout=15) as response:
        payload = json.loads(response.read().decode("utf-8"))

    if payload.get("status") != "OK":
        return {"success": False, "message": payload.get("status", "Unknown error"), "raw": payload}

    route = payload["routes"][0]
    leg = route["legs"][0]
    steps = [
        _strip_html_instructions(s.get("html_instructions", ""))
        for s in leg.get("steps", [])
    ]
    return {
        "success": True,
        "distance": leg.get("distance", {}).get("text"),
        "duration": leg.get("duration", {}).get("text"),
        "start_address": leg.get("start_address"),
        "end_address": leg.get("end_address"),
        "steps": steps,
        "google_maps_url": f"https://www.google.com/maps/dir/?api=1&origin={urllib.parse.quote(origin)}&destination={urllib.parse.quote(destination)}&travelmode=walking",
    }


def _google_geolocate_from_ip() -> Dict[str, Any]:
    api_key = _maps_api_key()
    if not api_key:
        return {"success": False, "message": "GOOGLE_MAPS_API_KEY is missing."}

    url = f"https://www.googleapis.com/geolocation/v1/geolocate?key={urllib.parse.quote(api_key)}"
    payload = json.dumps({"considerIp": True}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        return {"success": False, "message": f"Geolocation failed: {exc}"}

    location = body.get("location") or {}
    lat = location.get("lat")
    lng = location.get("lng")
    if lat is None or lng is None:
        return {"success": False, "message": "Geolocation did not return coordinates.", "raw": body}

    return {
        "success": True,
        "lat": float(lat),
        "lng": float(lng),
        "accuracy_meters": body.get("accuracy"),
        "raw": body,
    }


def _google_reverse_geocode(lat: float, lng: float) -> Dict[str, Any]:
    api_key = _maps_api_key()
    if not api_key:
        return {"success": False, "message": "GOOGLE_MAPS_API_KEY is missing."}

    params = urllib.parse.urlencode(
        {
            "latlng": f"{lat},{lng}",
            "key": api_key,
        }
    )
    url = f"https://maps.googleapis.com/maps/api/geocode/json?{params}"
    try:
        with urllib.request.urlopen(url, timeout=15) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        return {"success": False, "message": f"Reverse geocoding failed: {exc}"}

    if body.get("status") != "OK":
        return {
            "success": False,
            "message": body.get("status", "Unknown geocode error"),
            "raw": body,
        }

    results = body.get("results", [])
    first = results[0] if results else {}
    return {
        "success": True,
        "formatted_address": first.get("formatted_address"),
        "place_id": first.get("place_id"),
        "raw": first,
    }


def _get_live_location_bundle() -> Dict[str, Any]:
    geo = _google_geolocate_from_ip()
    provider = "google_geolocation"
    if not geo.get("success"):
        # Fallback when Google Geolocation API is not enabled.
        try:
            with urllib.request.urlopen("https://ipapi.co/json/", timeout=12) as response:
                ip_data = json.loads(response.read().decode("utf-8"))
            lat = ip_data.get("latitude")
            lng = ip_data.get("longitude")
            if lat is None or lng is None:
                return geo
            geo = {
                "success": True,
                "lat": float(lat),
                "lng": float(lng),
                "accuracy_meters": None,
                "raw": ip_data,
            }
            provider = "ip_fallback"
        except Exception:
            return geo

    lat = float(geo["lat"])
    lng = float(geo["lng"])
    reverse = _google_reverse_geocode(lat, lng)
    maps_link = f"https://maps.google.com/?q={lat},{lng}"
    output = {
        "success": True,
        "lat": lat,
        "lng": lng,
        "accuracy_meters": geo.get("accuracy_meters"),
        "maps_link": maps_link,
        "provider": provider,
    }
    if reverse.get("success"):
        output["address"] = reverse.get("formatted_address")
        output["place_id"] = reverse.get("place_id")
    else:
        output["address"] = None
        output["reverse_geocode_error"] = reverse.get("message")
    return output


def _strip_html_instructions(text: str) -> str:
    no_tags = re.sub(r"<[^>]+>", " ", text or "")
    return " ".join(html.unescape(no_tags).split())


def _build_tts():
    eleven_key = _get_env("ELEVENLABS_API_KEY")
    deepgram_key = _get_env("DEEPGRAM_API_KEY")

    if eleven_key:
        try:
            return elevenlabs.TTS(
                api_key=eleven_key,
                voice_id=_get_env("ELEVENLABS_VOICE_ID", "VR6AewLTigWG4xSOukaG"),
                model_id=_get_env("ELEVENLABS_MODEL", "eleven_multilingual_v2"),
            )
        except Exception as exc:
            logger.warning("ElevenLabs TTS init failed, falling back to Deepgram: %s", exc)

    if deepgram_key:
        return deepgram.TTS(api_key=deepgram_key)

    return elevenlabs.TTS()


async def create_agent(**kwargs) -> Agent:
    gemini_key = _get_env("GEMINI_API_KEY") or _get_env("GOOGLE_API_KEY")
    llm = gemini.LLM("gemini-2.5-flash", api_key=(gemini_key or None))
    processor = VisionAssistProcessor(yolo_model_path=_get_env("YOLO_MODEL", "yolov8n.pt"), fps=5)
    navigator = IndoorNavigator()

    agent = Agent(
        edge=getstream.Edge(),
        agent_user=User(name="Vision Guide", id="agent"),
        instructions="Read @instructions.md",
        processors=[processor],
        llm=llm,
        tts=_build_tts(),
        stt=deepgram.STT(eager_turn_detection=False),
    )

    @agent.events.subscribe
    async def on_llm_error(event: CoreLLMErrorEvent):
        msg = (event.error_message or "").strip()
        logger.error("LLM error: %s", msg)
        low = msg.lower()
        if "api key not found" in low or "api_key_invalid" in low or "invalid api key" in low:
            await agent.say(
                "I cannot access Gemini right now. Please check the Gemini API key in your final one dot env file."
            )
        elif "quota" in low or "resource_exhausted" in low or "too many requests" in low:
            await agent.say(
                "Gemini quota is exhausted right now. Please wait and retry, or switch to a billed key."
            )
        else:
            await agent.say("I hit a model error. Please try that again.")

    @agent.events.subscribe
    async def on_gemini_llm_error(event: gemini_events.LLMErrorEvent):
        msg = (event.error_message or "").strip()
        logger.error("Gemini LLM error: %s", msg)
        low = msg.lower()
        if "api key not found" in low or "api_key_invalid" in low or "invalid api key" in low:
            await agent.say(
                "I cannot access Gemini right now. Please check the Gemini API key in your final one dot env file."
            )
        elif "quota" in low or "resource_exhausted" in low or "too many requests" in low:
            await agent.say(
                "Gemini quota is exhausted right now. Please wait and retry, or switch to a billed key."
            )
        else:
            await agent.say("I hit a Gemini error. Please try again.")

    auto_register_state: Dict[str, Any] = {
        "last_phrase": "",
        "last_time": 0.0,
    }

    def _extract_face_name_from_text(text: str) -> str:
        normalized = " ".join((text or "").strip().split())
        patterns = [
            r"(?:remember|register|save)\s+(?:my\s+face|me|this\s+face|this\s+person|him|her)?\s*(?:as|name\s+as)\s+([a-zA-Z][a-zA-Z\s'-]{1,40})",
            r"my\s+name\s+is\s+([a-zA-Z][a-zA-Z\s'-]{1,40})",
        ]
        for pat in patterns:
            match = re.search(pat, normalized, flags=re.IGNORECASE)
            if match:
                raw = " ".join(match.group(1).split())
                # Title-case each token for cleaner storage.
                return " ".join(part.capitalize() for part in raw.split(" "))
        return ""

    @agent.events.subscribe
    async def auto_register_face_from_voice(event: STTTranscriptEvent):
        text = (event.text or "").strip()
        if not text:
            return
        name = _extract_face_name_from_text(text)
        if not name:
            return

        now = asyncio.get_running_loop().time()
        if (
            auto_register_state["last_phrase"] == text.lower()
            and now - float(auto_register_state["last_time"]) < 3.0
        ):
            return
        auto_register_state["last_phrase"] = text.lower()
        auto_register_state["last_time"] = now

        result = processor.register_current_face_as(name)
        if result.get("success"):
            await agent.say(
                f"Done. I have registered the visible face as {name}."
            )
        else:
            await agent.say(str(result.get("message", "I could not register the face right now.")))

    @llm.register_function(description="Find the shortest indoor path from start node to destination node in a graph profile: campus or home.")
    async def route_indoor(profile: str, start: str, destination: str) -> Dict[str, Any]:
        result = navigator.route(profile, start, destination)
        return {
            "profile": profile,
            "path": result.path,
            "total_distance": result.total_distance,
            "instructions": result.instructions,
        }

    @llm.register_function(
        description="Navigate to an indoor destination with optional start node. If start is omitted, use profile default entry point."
    )
    async def navigate_indoor(
        profile: str,
        destination: str,
        start: str = "",
    ) -> Dict[str, Any]:
        result = navigator.route_to_destination(
            profile,
            destination,
            start=start.strip() or None,
        )
        return {
            "profile": profile,
            "start": (start.strip() or navigator.default_start.get(profile)),
            "path": result.path,
            "total_distance": result.total_distance,
            "instructions": result.instructions,
        }

    @llm.register_function(description="Find nearest graph node from coordinate x,y inside a graph profile: campus or home.")
    async def nearest_indoor_node(profile: str, x: float, y: float) -> Dict[str, Any]:
        return {"profile": profile, "nearest_node": navigator.nearest_node(profile, x, y)}

    @llm.register_function(description="List all nodes for an indoor graph profile: campus or home.")
    async def list_indoor_nodes(profile: str) -> Dict[str, Any]:
        return {"profile": profile, "nodes": navigator.get_graph_nodes(profile)}

    @llm.register_function(description="Replace or add a graph profile using JSON object with node coordinates and neighbors.")
    async def set_indoor_graph(profile: str, graph_json: str) -> Dict[str, Any]:
        graph = json.loads(graph_json)
        navigator.set_graph(profile, graph)
        return {"success": True, "profile": profile, "node_count": len(graph)}

    @llm.register_function(description="Return currently detected nearby obstacles from YOLO vision.")
    async def get_obstacle_warnings() -> Dict[str, Any]:
        obstacles = processor.get_obstacles()
        high = [o for o in obstacles if float(o["confidence"]) >= 0.55]
        return {"obstacles": obstacles, "high_priority": high}

    @llm.register_function(description="Locate a specific object in the current camera frame and return direction and distance hint.")
    async def locate_object(object_name: str) -> Dict[str, Any]:
        return processor.locate_object(object_name)

    @llm.register_function(description="Return a compact safety brief from current obstacles for immediate navigation decisions.")
    async def get_navigation_safety_brief() -> Dict[str, Any]:
        return processor.get_navigation_safety_brief()

    @llm.register_function(description="Remember the currently visible face with a name for familiar face matching.")
    async def remember_my_face(name: str) -> Dict[str, Any]:
        return processor.register_current_face_as(name)

    @llm.register_function(description="List known familiar faces currently stored by the security-style face memory.")
    async def get_known_faces() -> Dict[str, Any]:
        faces = processor.get_known_faces()
        return {"known_faces": faces, "count": len(faces)}

    @llm.register_function(description="Return recently seen faces from camera tracking.")
    async def get_recent_faces() -> Dict[str, Any]:
        faces = processor.get_recent_faces()
        return {"recent_faces": faces, "count": len(faces)}

    @llm.register_function(description="Analyze latest camera frame and read scene text/context using Gemini 2.5 Flash multimodal API.")
    async def read_scene_context(prompt: str = "Describe important text, signs, and safety-relevant context in this view.") -> Dict[str, Any]:
        image_bytes = processor.snapshot_jpeg()
        if not image_bytes:
            return {"success": False, "message": "No camera frame available yet."}

        if not gemini_key:
            return {"success": False, "message": "GEMINI_API_KEY or GOOGLE_API_KEY is missing."}

        def _run_generation() -> Any:
            client = Client(api_key=gemini_key)
            return client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    prompt,
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                ],
            )

        response = await asyncio.to_thread(_run_generation)
        text = getattr(response, "text", None) or ""
        return {"success": True, "analysis": text.strip()}

    @llm.register_function(description="Get outdoor walking directions using Google Directions API.")
    async def get_outdoor_walking_directions(origin: str, destination: str) -> Dict[str, Any]:
        return await asyncio.to_thread(_google_maps_directions, origin, destination)

    @llm.register_function(description="Get the current live location from Google Geolocation API (IP based) and reverse geocode it.")
    async def get_live_location() -> Dict[str, Any]:
        return await asyncio.to_thread(_get_live_location_bundle)

    @llm.register_function(description="Get walking directions from current live location to a destination.")
    async def get_walking_directions_from_live_location(destination: str) -> Dict[str, Any]:
        live = await asyncio.to_thread(_get_live_location_bundle)
        if not live.get("success"):
            return live
        origin = f"{live['lat']},{live['lng']}"
        directions = await asyncio.to_thread(_google_maps_directions, origin, destination)
        return {
            "success": bool(directions.get("success")),
            "live_location": live,
            "directions": directions,
        }

    @llm.register_function(description="Create a live location share payload for family or caretaker alerts.")
    async def share_live_location(lat: float, lng: float, contact_name: str) -> Dict[str, Any]:
        maps_link = f"https://maps.google.com/?q={lat},{lng}"
        return {
            "success": True,
            "contact_name": contact_name,
            "lat": lat,
            "lng": lng,
            "maps_link": maps_link,
            "message": f"Live location for {contact_name}: {maps_link}",
        }

    @llm.register_function(description="Create a live location share payload by auto-detecting current location.")
    async def share_current_live_location(contact_name: str) -> Dict[str, Any]:
        live = await asyncio.to_thread(_get_live_location_bundle)
        if not live.get("success"):
            return live
        lat = float(live["lat"])
        lng = float(live["lng"])
        maps_link = str(live["maps_link"])
        return {
            "success": True,
            "contact_name": contact_name,
            "lat": lat,
            "lng": lng,
            "address": live.get("address"),
            "accuracy_meters": live.get("accuracy_meters"),
            "maps_link": maps_link,
            "message": f"Live location for {contact_name}: {maps_link}",
        }

    @llm.register_function(description="Create an emergency alert payload with location and short message.")
    async def trigger_emergency_alert(lat: float, lng: float, reason: str) -> Dict[str, Any]:
        maps_link = f"https://maps.google.com/?q={lat},{lng}"
        return {
            "success": True,
            "reason": reason,
            "maps_link": maps_link,
            "alert_message": f"Emergency alert: {reason}. Current location: {maps_link}",
        }

    @llm.register_function(description="Create an emergency alert payload using current live location.")
    async def trigger_emergency_alert_from_live_location(
        reason: str,
        contact_name: str = "",
    ) -> Dict[str, Any]:
        live = await asyncio.to_thread(_get_live_location_bundle)
        if not live.get("success"):
            return live
        maps_link = str(live["maps_link"])
        recipient = contact_name.strip() or "emergency contact"
        return {
            "success": True,
            "contact_name": recipient,
            "reason": reason,
            "lat": live.get("lat"),
            "lng": live.get("lng"),
            "address": live.get("address"),
            "accuracy_meters": live.get("accuracy_meters"),
            "maps_link": maps_link,
            "alert_message": f"Emergency alert for {recipient}: {reason}. Current location: {maps_link}",
        }

    @llm.register_function(description="Capture and store suspicious activity evidence from current frame.")
    async def capture_suspicious_activity(reason: str) -> Dict[str, Any]:
        return processor.capture_suspicious_activity(reason)

    @llm.register_function(description="List recent suspicious activity captures.")
    async def get_suspicious_activity(limit: int = 10) -> Dict[str, Any]:
        return processor.get_suspicious_activity(limit=limit)

    @llm.register_function(description="Create a suspicious activity report payload that includes alert text and evidence event id.")
    async def report_suspicious_activity(
        contact_name: str,
        reason: str,
        lat: float,
        lng: float,
    ) -> Dict[str, Any]:
        captured = processor.capture_suspicious_activity(reason)
        maps_link = f"https://maps.google.com/?q={lat},{lng}"
        return {
            "success": True,
            "contact_name": contact_name,
            "reason": reason,
            "event_id": captured.get("event_id"),
            "maps_link": maps_link,
            "message": f"Suspicious activity detected: {reason}. Location: {maps_link}. Event: {captured.get('event_id')}",
        }

    return agent


async def join_call(agent: Agent, call_type: str, call_id: str, **kwargs) -> None:
    call = await agent.create_call(call_type, call_id)
    async with agent.join(call):
        await agent.say("Vision Guide is online. I am ready to help.")
        await agent.finish()


if __name__ == "__main__":
    Runner(AgentLauncher(create_agent=create_agent, join_call=join_call)).cli()
