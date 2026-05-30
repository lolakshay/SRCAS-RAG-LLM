import speech_recognition as sr
from faster_whisper import WhisperModel
import os
import subprocess
import time

DEVICE = "cpu" 
MODEL_SIZE = "medium" # Options: tiny, base, small, medium, large

print(f"🔄 Initializing Whisper Model ({MODEL_SIZE})...")
model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type="int8")
print("✅ Model Loaded. System Ready.\n")

def record_user_input():
    """
    Simulates the Frontend: Listens to the microphone and saves a temp file.
    """
    r = sr.Recognizer()
    r.pause_threshold = 1.5 
    
    with sr.Microphone() as source:
        print("🎧 Calibrating microphone... (Please stay silent)")
        r.adjust_for_ambient_noise(source, duration=1)
        
        print("\n" + "="*40)
        print("🔴 RECORDING... Speak now (Any language)")
        print("="*40)
        
        # This listens until the user stops speaking
        audio = r.listen(source)
        
        print("⏹️ Recording stopped. Sending to backend...")
        
    # Save as temporary WAV file
    filename = "temp_input.wav"
    with open(filename, "wb") as f:
        f.write(audio.get_wav_data())
    
    return filename

def process_audio_backend(filename):
    print(f"DEBUG: process_audio_backend called with {filename}")
    
    # 1. FILE SIZE CHECK
    try:
        file_size = os.path.getsize(filename)
        print(f"DEBUG: Input audio file size: {file_size} bytes")
        
        # 3451 bytes seen in logs.
        # Lower limit to 1KB (1024 bytes) to accept authentic short word commands like "Hi".
        if file_size < 1024:
            print("⚠️ Audio too short/empty (Likely just header).")
            # Return specific error text the frontend can handle, or just empty
            return "" 
    except Exception as e:
        print(f"Error checking file size: {e}")
        return ""

    print("⚙️ Processing audio (Translating to English)...")
    
    try:
        # task="translate" forces the output to be English, regardless of input language
        segments, info = model.transcribe(filename, task="translate", beam_size=5)
        
        print(f"DEBUG: Detected language '{info.language}' with probability {info.language_probability:.2f}")
        print(f"DEBUG: Audio Duration: {info.duration:.2f}s")
        
        # 2. CONFIDENCE THRESHOLD
        # If probability is low, it often means noise is being interpreted as a rare language (like 'cy' Welsh).
        if info.language_probability < 0.5:
             print(f"⚠️ Low confidence ({info.language_probability:.2f}). Likely noise. Ignoring.")
             return ""

        # Combine segments into one string
        english_text = " ".join([segment.text for segment in segments]).strip()
        
        # 3. SILENCE/HALLUCINATION CHECK
        # Whisper notoriously outputs "Thank you." or "MBC News." on silence.
        bad_outputs = ["Thank you.", "Bye.", "MBC News.", "."]
        if not english_text or english_text in bad_outputs or len(english_text) < 2:
            print("⚠️ Transcription empty or hallucinated. Ignoring.")
            return ""

        print(f"DEBUG: Transcription complete. Text: {english_text}")
        
        return english_text
    except Exception as e:
        print(f"DEBUG: Error in process_audio_backend: {e}")
        return f"Error processing audio: {str(e)}"

# MAIN WORKFLOW LOOP
def main():
    while True:
        try:
            # 1. INPUT (Voice)
            input("Press Enter to start recording (or Ctrl+C to quit)...")
            audio_file = record_user_input()
            
            # 2. PROCESS (Speech-to-Text Translation)
            translated_text = process_audio_backend(audio_file)
            print(f"\n📝 Translated Input: \"{translated_text}\"")
            
            if not translated_text:
                print("⚠️ No speech detected. Try again.")
                continue
            # Cleanup temp file
            if os.path.exists(audio_file):
                os.remove(audio_file)

        except KeyboardInterrupt:
            print("\nExiting demo.")
            break

if __name__ == "__main__":
    main()


# Helper function to process uploaded file directly
def translate_audio_file(file_path):
    return process_audio_backend(file_path)
