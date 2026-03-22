"""
Voice Input System for LLM Council
Supports both local Whisper and API-based transcription
"""

import sounddevice as sd
import soundfile as sf
import numpy as np
import os
import tempfile
from typing import Optional
import json

# Try importing Whisper (local)
try:
    import whisper
    WHISPER_LOCAL_AVAILABLE = True
except ImportError:
    WHISPER_LOCAL_AVAILABLE = False
    print("⚠️  Local Whisper not available. Install with: pip install openai-whisper")

# Try importing OpenAI API
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("⚠️  OpenAI API not available. Install with: pip install openai")


class VoiceInput:
    """Handle voice recording and transcription"""
    
    def __init__(self, method: str = "auto"):
        """
        Initialize voice input
        
        Args:
            method: "local", "api", or "auto" (tries API first, then local)
        """
        self.method = method
        self.sample_rate = 16000  # Whisper expects 16kHz
        self.local_model = None
        self.openai_client = None
        
        # Setup based on method
        if method == "local" or method == "auto":
            if WHISPER_LOCAL_AVAILABLE:
                print("🎤 Loading Whisper model (first time is slow)...")
                self.local_model = whisper.load_model("base")  # base, small, medium, large
                print("✅ Local Whisper ready!")
            elif method == "local":
                raise RuntimeError("Local Whisper not available!")
        
        if method == "api" or method == "auto":
            if OPENAI_AVAILABLE:
                api_key = os.getenv('OPENAI_API_KEY')
                if api_key:
                    self.openai_client = OpenAI(api_key=api_key)
                    print("✅ OpenAI Whisper API ready!")
                elif method == "api":
                    raise RuntimeError("OPENAI_API_KEY not set!")
    
    def record_audio(self, duration: Optional[int] = None, 
                     stop_on_silence: bool = True) -> str:
        """
        Record audio from microphone
        
        Args:
            duration: Max duration in seconds (None = until Enter pressed)
            stop_on_silence: Stop recording after silence
            
        Returns:
            Path to recorded audio file
        """
        print("\n🎤 Recording... ", end="", flush=True)
        
        if duration:
            print(f"(recording for {duration}s)")
            audio_data = sd.rec(
                int(duration * self.sample_rate),
                samplerate=self.sample_rate,
                channels=1,
                dtype='float32'
            )
            sd.wait()
        else:
            print("(Press Enter to stop)")
            
            # Record in chunks
            chunks = []
            recording = True
            
            import threading
            def stop_recording():
                nonlocal recording
                input()
                recording = False
            
            # Start stop listener in background
            stop_thread = threading.Thread(target=stop_recording, daemon=True)
            stop_thread.start()
            
            # Record chunks
            chunk_duration = 0.5  # 500ms chunks
            while recording:
                chunk = sd.rec(
                    int(chunk_duration * self.sample_rate),
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype='float32'
                )
                sd.wait()
                chunks.append(chunk)
            
            audio_data = np.concatenate(chunks, axis=0)
        
        print("✅ Recording complete!")
        
        # Save to temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        sf.write(temp_file.name, audio_data, self.sample_rate)
        
        return temp_file.name
    
    def transcribe_local(self, audio_path: str, language: Optional[str] = None) -> str:
        """Transcribe using local Whisper model"""
        if not self.local_model:
            raise RuntimeError("Local Whisper model not loaded!")
        
        print("🔄 Transcribing locally...")
        
        result = self.local_model.transcribe(
            audio_path,
            language=language,
            fp16=False  # Use CPU
        )
        
        return result['text'].strip()
    
    def transcribe_api(self, audio_path: str, language: Optional[str] = None) -> str:
        """Transcribe using OpenAI Whisper API"""
        if not self.openai_client:
            raise RuntimeError("OpenAI client not initialized!")
        
        print("🔄 Transcribing via API...")
        
        with open(audio_path, 'rb') as audio_file:
            transcript = self.openai_client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language=language
            )
        
        return transcript.text.strip()
    
    def transcribe(self, audio_path: str, language: Optional[str] = None) -> str:
        """
        Transcribe audio file
        
        Args:
            audio_path: Path to audio file
            language: Language code (e.g., 'en', 'es', 'fr') or None for auto-detect
            
        Returns:
            Transcribed text
        """
        # Try API first if available and method is auto/api
        if self.method in ["api", "auto"] and self.openai_client:
            try:
                return self.transcribe_api(audio_path, language)
            except Exception as e:
                print(f"⚠️  API transcription failed: {e}")
                if self.method == "api":
                    raise
                print("🔄 Falling back to local transcription...")
        
        # Try local if available
        if self.local_model:
            return self.transcribe_local(audio_path, language)
        
        raise RuntimeError("No transcription method available!")
    
    def voice_to_text(self, duration: Optional[int] = None, 
                     language: Optional[str] = None) -> str:
        """
        Complete voice-to-text pipeline
        
        Args:
            duration: Recording duration (None = manual stop)
            language: Language code or None for auto-detect
            
        Returns:
            Transcribed text
        """
        # Record
        audio_path = self.record_audio(duration)
        
        try:
            # Transcribe
            text = self.transcribe(audio_path, language)
            print(f"📝 Transcribed: {text}")
            return text
        finally:
            # Cleanup temp file
            try:
                os.unlink(audio_path)
            except:
                pass


# Test function
def test_voice_input():
    """Test voice input system"""
    print("=" * 70)
    print("VOICE INPUT TEST")
    print("=" * 70)
    
    # Check what's available
    print("\n📊 Available methods:")
    print(f"  Local Whisper: {'✅' if WHISPER_LOCAL_AVAILABLE else '❌'}")
    print(f"  OpenAI API: {'✅' if OPENAI_AVAILABLE and os.getenv('OPENAI_API_KEY') else '❌'}")
    
    # Initialize
    try:
        voice = VoiceInput(method="auto")
        
        print("\n" + "=" * 70)
        print("Test: Record 5 seconds of audio")
        print("Speak clearly after the prompt!")
        print("=" * 70)
        
        input("\nPress Enter to start recording...")
        
        text = voice.voice_to_text(duration=5)
        
        print("\n" + "=" * 70)
        print("✅ SUCCESS!")
        print(f"You said: {text}")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTroubleshooting:")
        print("1. Install: pip install openai-whisper sounddevice soundfile")
        print("2. Set OPENAI_API_KEY in .env for API method")
        print("3. Make sure microphone is connected")


if __name__ == "__main__":
    test_voice_input()