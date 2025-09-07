from __future__ import annotations

import asyncio
import os
import numpy as np
import sounddevice as sd
from textual import events
from textual.app import App, ComposeResult
from textual.containers import Container
from textual.reactive import reactive
from textual.widgets import RichLog, Static
from typing_extensions import override

from agents.voice import StreamedAudioInput, VoicePipeline

# Load OpenAI API key from environment
if "OPENAI_API_KEY" not in os.environ:
    raise RuntimeError("Please set your OpenAI API key in the environment variable OPENAI_API_KEY")

# Import MyWorkflow
try:
    from my_workflow import MyWorkflow
except ImportError:
    # This will try to import from the same directory
    from my_workflow import MyWorkflow

CHUNK_LENGTH_S = 0.05
SAMPLE_RATE = 24000
FORMAT = np.int16
CHANNELS = 1


class Header(Static):
    session_id = reactive("")

    @override
    def render(self) -> str:
        return "Speak to the agent. Press K to start/stop recording."


class AudioStatusIndicator(Static):
    is_recording = reactive(False)
    volume_bar = reactive("")

    @override
    def render(self) -> str:
        status = (
            "🔴 Recording... (Press K to stop)"
            if self.is_recording
            else "⚪ Press K to start recording (Q to quit)"
        )
        return f"{status}\n{self.volume_bar}"


class RealtimeApp(App[None]):
    CSS = """
        Screen { background: #1a1b26; }
        Container { border: double rgb(91, 164, 91); }
        #bottom-pane {
            width: 100%; height: 78%;
            border: round rgb(205, 133, 63);
            content-align: center middle;
        }
        #status-indicator, #session-display {
            height: 4; content-align: center middle;
            background: #2a2b36; border: solid rgb(91, 164, 91);
            margin: 1 1;
        }
        Static { color: white; }
    """

    should_send_audio: asyncio.Event
    audio_player: sd.OutputStream

    def __init__(self) -> None:
        super().__init__()
        self.should_send_audio = asyncio.Event()
        self._audio_input = StreamedAudioInput()
        self.pipeline = VoicePipeline(
            workflow=MyWorkflow(secret_word="hi", on_start=self._on_transcription)
        )
        # Output audio to default speaker
        self.audio_player = sd.OutputStream(
            samplerate=SAMPLE_RATE, channels=CHANNELS, dtype=FORMAT
        )
        self.is_pipeline_running = False

    def _on_transcription(self, transcription: str) -> None:
        try:
            self.query_one("#bottom-pane", RichLog).write(f"🎤 You said: {transcription}")
        except Exception as e:
            self.query_one("#bottom-pane", RichLog).write(f"❌ Transcription error: {e}")

    @override
    def compose(self) -> ComposeResult:
        with Container():
            yield Header(id="session-display")
            yield AudioStatusIndicator(id="status-indicator")
            yield RichLog(id="bottom-pane", wrap=True, highlight=True, markup=True)

    async def on_mount(self) -> None:
        bottom_pane = self.query_one("#bottom-pane", RichLog)
        bottom_pane.write("🚀 Starting application...")
        self.run_worker(self.start_voice_pipeline())
        self.run_worker(self.send_mic_audio())

    async def start_voice_pipeline(self) -> None:
        bottom_pane = self.query_one("#bottom-pane", RichLog)
        
        # Try to start audio player
        try:
            self.audio_player.start()
            bottom_pane.write("✅ Audio player started successfully")
        except Exception as e:
            bottom_pane.write(f"❌ Failed to start audio player: {e}")
            return

        # Start pipeline
        try:
            bottom_pane.write("🔄 Starting voice pipeline...")
            self.result = await self.pipeline.run(self._audio_input)
            self.is_pipeline_running = True
            bottom_pane.write("✅ Voice pipeline started successfully")
        except Exception as e:
            bottom_pane.write(f"❌ Pipeline failed to start: {type(e).__name__}: {e}")
            return

        # Stream events
        try:
            bottom_pane.write("🎯 Listening for pipeline events...")
            async for event in self.result.stream():
                if event.type == "voice_stream_event_audio":
                    try:
                        self.audio_player.write(event.data)
                        bottom_pane.write(f"🔊 Received audio: {len(event.data)} bytes")
                    except Exception as e:
                        bottom_pane.write(f"❌ Audio playback error: {e}")
                elif event.type == "voice_stream_event_response":
                    bottom_pane.write(f"🤖 Agent says: {event.response}")
                elif event.type == "voice_stream_event_lifecycle":
                    bottom_pane.write(f"⚡ Lifecycle: {event.event}")
                elif event.type == "voice_stream_event_transcription":
                    bottom_pane.write(f"📝 Transcription: {event.transcription}")
                else:
                    bottom_pane.write(f"[debug] Other event: {event.type}")
        except Exception as e:
            bottom_pane.write(f"❌ Pipeline stream error: {type(e).__name__}: {e}")
        finally:
            self.audio_player.close()
            self.is_pipeline_running = False

    async def send_mic_audio(self) -> None:
        read_size = int(SAMPLE_RATE * CHUNK_LENGTH_S)
        bottom_pane = self.query_one("#bottom-pane", RichLog)

        try:
            bottom_pane.write("🎤 Initializing microphone...")
            stream = sd.InputStream(
                channels=CHANNELS,
                samplerate=SAMPLE_RATE,
                dtype=FORMAT,
            )
            stream.start()
            bottom_pane.write("✅ Microphone started successfully")
        except Exception as e:
            bottom_pane.write(f"❌ Cannot open microphone: {e}")
            return

        status_indicator = self.query_one(AudioStatusIndicator)
        audio_chunks_sent = 0

        try:
            while True:
                if stream.read_available < read_size:
                    await asyncio.sleep(0.01)
                    continue

                await self.should_send_audio.wait()
                status_indicator.is_recording = True

                data, _ = stream.read(read_size)
                data = np.array(data, dtype=np.int16).flatten()
                
                # Debug: Check if we're getting audio data
                audio_level = np.max(np.abs(data))
                if audio_chunks_sent % 20 == 0:  # Log every 20 chunks to avoid spam
                    bottom_pane.write(f"🎤 Audio chunk: {len(data)} samples, max amplitude: {audio_level}")

                # Volume bar (scaled)
                volume_norm = np.linalg.norm(data) / (len(data) * 32768)
                bar_length = int(min(30, volume_norm * 60))
                status_indicator.volume_bar = "🔊 " + "█" * bar_length

                # Only send audio if pipeline is running
                if self.is_pipeline_running:
                    await self._audio_input.add_audio(data)
                audio_chunks_sent += 1
                await asyncio.sleep(0.01)
        except Exception as e:
            bottom_pane.write(f"❌ Mic error: {e}")
        finally:
            stream.stop()
            stream.close()

    async def on_key(self, event: events.Key) -> None:
        if event.key == "q":
            self.exit()
            return

        if event.key == "k":
            bottom_pane = self.query_one("#bottom-pane", RichLog)
            status_indicator = self.query_one(AudioStatusIndicator)
            if status_indicator.is_recording:
                self.should_send_audio.clear()
                status_indicator.is_recording = False
                status_indicator.volume_bar = ""
                bottom_pane.write("⏹️ Stopped recording")
                # Signal end of audio input
                if hasattr(self, '_audio_input') and hasattr(self._audio_input, 'signal_end_of_input'):
                    self._audio_input.signal_end_of_input()
            else:
                self.should_send_audio.set()
                status_indicator.is_recording = True
                bottom_pane.write("▶️ Started recording")


if __name__ == "__main__":
    print("Available devices:", sd.query_devices())
    print("Using default input/output device:", sd.default.device)

    app = RealtimeApp()
    app.run()