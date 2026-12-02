
import { GoogleGenAI, LiveServerMessage, Modality, Type, FunctionDeclaration, StartSensitivity, EndSensitivity } from '@google/genai';
import { createPcmBlob, decodeAudioData, blobToBase64 } from './audioUtils';
import { AppConfig, LogEntry, RobotEvent, ScreenDisplay } from '../types';
import RobotBridge from './robotBridge';
import { RobotEvents } from './robotEvents';

/**
 * Gemini's tools and system prompt come from the robot (GET /tools): they are
 * written in Python, in lab/ (lab/prompt.md, and the @tool functions). Every tool call is
 * sent back to the robot (POST /tools/<name>), and its {success, message} goes
 * to Gemini as the result. Only `speak` lives here: text-only models use it to
 * talk through the browser's speech synthesis.
 */
const SPEAK_TOOL: FunctionDeclaration = {
  name: 'speak',
  description: 'Speak a message out loud to the user via voice synthesis. Use this tool whenever you want to talk, reply, narrate actions, or converse.',
  parameters: {
    type: Type.OBJECT,
    properties: { text: { type: Type.STRING, description: 'The text message to synthesize and speak aloud.' } },
    required: ['text'],
  },
};

export function isAudioOutputModel(modelName: string): boolean {
  const name = modelName.toLowerCase();
  if (name.includes('robotics') || name.includes('er-2') || name.includes('er2')) {
    return false;
  }
  return true;
}

export class GeminiLiveService {
  private ai: GoogleGenAI | null = null;
  private sessionPromise: Promise<any> | null = null;
  private audioContext: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private inputScriptProcessor: ScriptProcessorNode | null = null;
  private mediaStream: MediaStream | null = null;
  private nextStartTime = 0;
  private videoInterval: number | null = null;
  private volumeInterval: number | null = null;
  private queuedSources: AudioBufferSourceNode[] = [];
  private connected = false;
  private config: AppConfig;
  // the robot's events (sounds) go to Gemini as turns.
  private events: RobotEvents | null = null;
  private lastOutputLevel = 0;
  private caption = '';
  private heard = '';  // what Gemini heard the person say this turn (input transcript)
  // Pupper's own voice comes back through the microphone, and Gemini transcribes it as if a person said it (in the
  // field it heard itself say "It is safe to proceed" and tried to approve its own road crossing). A transcript
  // heard mostly while Pupper was talking (or just after), or that repeats what it just said, is sent as `own`, and
  // the robot server never takes it as a person's words (lab/attention.py).
  private heardParts = 0;
  private heardOwnParts = 0;
  private lastOwnVoiceAt = 0;
  private ownWords: { at: number; words: string[] }[] = [];  // what Pupper said lately (its transcript, its cues)
  private static OWN_TAIL_MS = 700;  // the room's echo: this long after Pupper stops, it can still be heard
  private static OWN_WORDS_MS = 20000;
  // Pupper speaks only when addressed by name (lab/attention.py enforces the same for tool calls): Gemini
  // Live hears everyone nearby, and answered bystanders' talk. A turn may be spoken when "Pupper" (or how
  // the transcript hears it: Popper, Puffer, Bopper, Copper, Papa, Pup) was said in the last FOLLOW_UP_MS,
  // or when the turn answers a message from Pupper's own body (a navigation question, an emergency).
  // (and from the field test: Hopper, Pepper, Ppper, and "Upper" starting a sentence; the same as lab/attention.py)
  private static WAKE = /(?:\b(?:hey[\s,]+)?(?:(?!paper\b)[pbc][aou]p{1,2}(?:er|a|y)|puffer|pup|hopper|pepper|ppper)\b|^\W*(?:hey[\s,]+)?upper\b)/i;
  private static FOLLOW_UP_MS = 30000;
  private addressedUntil = 0;
  private robotTurnOpen = false;  // a turn started by a robot event: always spoken
  private quietLogged = false;
  private captionTimer: number | null = null;

  public robotBridge: RobotBridge;

  // Callbacks
  onLog: (entry: LogEntry) => void;
  onAudioLevel: (level: number) => void;
  onDisconnect: () => void;
  /** Captions: what Pupper is saying, as text (null when it is done). */
  onCaption: (text: string | null) => void = () => {};

  constructor(
    config: AppConfig,
    onLog: (entry: LogEntry) => void,
    onAudioLevel: (level: number) => void,
    onDisconnect: () => void
  ) {
    this.config = config;
    this.robotBridge = new RobotBridge(config.robotApiUrl);
    this.onLog = onLog;
    this.onAudioLevel = onAudioLevel;
    this.onDisconnect = onDisconnect;
    this.queuedSources = [];
  }

  async connect(apiKey: string, config: AppConfig, videoElement: HTMLVideoElement) {
    this.config = config;
    this.ai = new GoogleGenAI({ apiKey: apiKey });

    this.audioContext = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 24000 });
    
    // Create Analyser for output audio to visualize speaker sound
    this.analyser = this.audioContext.createAnalyser();
    this.analyser.fftSize = 512;
    this.analyser.smoothingTimeConstant = 0.1;
    this.analyser.connect(this.audioContext.destination);

    this.startOutputVolumeMonitoring();

    const inputCtx = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 16000 });

    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      const tracks: MediaStreamTrack[] = [];

      // Try acquiring audio
      if (config.enableAudio) {
        try {
          const audioStream = await navigator.mediaDevices.getUserMedia({
            audio: {
              echoCancellation: true,
              noiseSuppression: true,
            }
          });
          tracks.push(...audioStream.getAudioTracks());
          this.log('info', 'Microphone connected successfully');
        } catch (audioErr: any) {
          this.log('error', `Microphone access failed: ${audioErr.message || audioErr}`);
          console.warn('Microphone error:', audioErr);
        }
      }

      // Try acquiring video
      if (config.enableVideo && config.cameraSource === 'browser') {
        try {
          const videoStream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 } }
          });
          tracks.push(...videoStream.getVideoTracks());
          this.log('info', 'Camera connected successfully');
        } catch (videoErr: any) {
          this.log('error', `Camera access failed: ${videoErr.message || videoErr}`);
          console.warn('Camera error:', videoErr);
        }
      }

      if (tracks.length > 0) {
        this.mediaStream = new MediaStream(tracks);
      }
    } else {
      this.log('error', 'MediaDevices API not available. Ensure you are on HTTPS or http://localhost');
      console.warn('MediaDevices API not available. Ensure you are on HTTPS or http://localhost');
    }

    if (config.enableVideo && config.cameraSource === 'browser' && videoElement && this.mediaStream && this.mediaStream.getVideoTracks().length > 0) {
      videoElement.srcObject = this.mediaStream;
      videoElement.play().catch(e => console.error("Video play failed", e));
    }

    const modelName = config.modelName === 'gemini-2.5-flash-native-audio-preview'
      ? 'gemini-2.5-flash-native-audio-preview-12-2025'
      : config.modelName;
    const isAudioOutput = isAudioOutputModel(modelName);

    // Ask the robot for Gemini's system prompt and tools (lab/prompt.md, the tools in lab/).
    const spec: any = await this.robotBridge.getTools();
    const robotTools: FunctionDeclaration[] = Array.isArray(spec?.tools) ? spec.tools : [];
    if (robotTools.length) {
      this.log('info', `Robot offers ${robotTools.length} tools: ${robotTools.map(t => t.name).join(', ')}`);
    } else {
      this.log('error', `Could not get tools from the robot (${spec?.message ?? 'no tools'}); Gemini can talk but not move.`);
    }
    let systemInstruction = [spec?.prompt, config.extraInstructions].filter(Boolean).join('\n\n');
    if (!isAudioOutput) {
      systemInstruction += '\n\nIMPORTANT: You do not have direct voice audio output. To speak out loud to the user or narrate your actions, you MUST invoke the "speak" function tool with your response text.';
    }

    const functionDeclarations = isAudioOutput ? robotTools : [...robotTools, SPEAK_TOOL];

    const liveConfig: any = {
      responseModalities: isAudioOutput ? [Modality.AUDIO] : [Modality.TEXT],
      systemInstruction: systemInstruction,
      tools: [{ functionDeclarations }],
      contextWindowCompression: { slidingWindow: {} },
      // When a person has finished talking. The default (END_SENSITIVITY_LOW) waits for a long
      // quiet, which a noisy room never gives it, so Pupper answered seconds late at a venue.
      // HIGH ends the turn after about half a second of no speech; LOW start sensitivity so
      // background chatter doesn't start turns. (Accepted by gemini-3.1-flash-live-preview.)
      realtimeInputConfig: {
        automaticActivityDetection: {
          startOfSpeechSensitivity: StartSensitivity.START_SENSITIVITY_LOW,
          endOfSpeechSensitivity: EndSensitivity.END_SENSITIVITY_HIGH,
          prefixPaddingMs: 200,
          silenceDurationMs: 600,
        },
      },
    };
    if (isAudioOutput && config.captions) {
      // the transcript of Pupper's own speech, shown on the face for people who can't hear it.
      liveConfig.outputAudioTranscription = {};
    }
    // What Gemini heard the person say: logged (debug view, and the robot server's log) so a
    // misheard command shows up as words, not as a surprise tool call.
    liveConfig.inputAudioTranscription = {};

    if (isAudioOutput) {
      liveConfig.speechConfig = {
        voiceConfig: { prebuiltVoiceConfig: { voiceName: config.voiceName } },
      };
      // Gemini 3.1 Flash Live rejects these Gemini 2.5-only options during
      // session setup, which otherwise looks like a successful connection
      // followed immediately by an unexplained WebSocket close.
      const supportsExperimentalAudioFeatures = !modelName.toLowerCase().includes('gemini-3.1');
      if (supportsExperimentalAudioFeatures && config.enableAffectiveDialog) {
        liveConfig.enableAffectiveDialog = true;
      }
      if (supportsExperimentalAudioFeatures && config.enableProactiveAudio) {
        liveConfig.proactivity = { proactiveAudio: true };
      }
    }

    // Connect and store the promise
    this.log('info', `Connecting to ${modelName} (Audio Output: ${isAudioOutput ? 'Native' : 'Flash TTS via speak tool'})...`);
    this.sessionPromise = this.ai.live.connect({
      model: modelName,
      config: liveConfig,
      callbacks: {
        onopen: () => {
          this.connected = true;
          this.log('info', 'Session connected');
          if (this.mediaStream) {
            this.setupAudioInput(inputCtx, this.mediaStream);
          }
          if (config.enableVideo) {
            this.setupVideoInput(videoElement, config.cameraSource);
          }
          // things that happen on the robot reach Gemini as turns.
          this.events = new RobotEvents(this.robotBridge, e => this.handleRobotEvent(e));
          this.events.start();
        },
        onmessage: async (msg: LiveServerMessage) => {
          if (!this.connected) return;
          await this.handleMessage(msg);
        },
        onclose: (event: CloseEvent) => {
          const details = [
            event.code ? `code ${event.code}` : '',
            event.reason || '',
          ].filter(Boolean).join(': ');
          this.log('error', `Session closed${details ? ` (${details})` : ''}`);
          this.cleanup();
          this.onDisconnect();
        },
        onerror: (err: ErrorEvent) => {
          const details = err.message || err.error?.message || String(err.error || 'WebSocket error');
          this.log('error', `Session error: ${details}`);
          console.log(err);
        }
      }
    });

    // Wait for connection to ensure validity
    await this.sessionPromise;
  }

  private startOutputVolumeMonitoring() {
    if (this.volumeInterval) clearInterval(this.volumeInterval);
    this.volumeInterval = window.setInterval(() => {
      if (!this.analyser) return;
      
      const array = new Uint8Array(this.analyser.fftSize);
      this.analyser.getByteTimeDomainData(array);
      
      let sum = 0;
      for (let i = 0; i < array.length; i++) {
        const a = (array[i] - 128) / 128;
        sum += a * a;
      }
      const rms = Math.sqrt(sum / array.length);
      // Boost factor to make mouth movement more visible
      this.lastOutputLevel = Math.min(1.0, rms * 3);
      this.onAudioLevel(this.lastOutputLevel);
    }, 50);
  }

  private setupAudioInput(ctx: AudioContext, stream: MediaStream) {
    const source = ctx.createMediaStreamSource(stream);
    this.inputScriptProcessor = ctx.createScriptProcessor(4096, 1, 1);
    
    this.inputScriptProcessor.onaudioprocess = (e) => {
      if (!this.connected || !this.sessionPromise) return;

      const inputData = e.inputBuffer.getChannelData(0);
      const pcmBlob = createPcmBlob(inputData);
      
      this.sessionPromise.then(session => {
        if (!this.connected) return;
        try {
           session.sendRealtimeInput({ 
             audio: { 
               data: pcmBlob.data, 
               mimeType: pcmBlob.mimeType 
             } 
           });
        } catch(err) {
           // Ignore errors if session is closing
        }
      });
    };

    source.connect(this.inputScriptProcessor);
    this.inputScriptProcessor.connect(ctx.destination);
  }

  // One frame a second goes to Gemini over the same WebSocket as the voice, so a big frame
  // delays the words behind it. Pupper's camera serves 1400 x 1050 JPEGs (on the order of 100-300 KB):
  // sent as they came, they filled a venue's few-Mbit uplink and Gemini answered seconds late. Both camera sources are scaled to LIVE_FRAME_PX on the long side first.
  private static readonly LIVE_FRAME_PX = 512;
  private static readonly LIVE_FRAME_JPEG_QUALITY = 0.6;
  private static readonly LIVE_FRAME_EVERY_MS = 1000;

  /** A small JPEG of an image or video frame for Gemini Live, or null if there is no picture yet. */
  private static async frameForGemini(
    picture: HTMLVideoElement | ImageBitmap, width: number, height: number, canvas: HTMLCanvasElement,
  ): Promise<Blob | null> {
    const ctx = canvas.getContext('2d');
    if (!ctx || !width || !height) return null;
    const scale = Math.min(1, GeminiLiveService.LIVE_FRAME_PX / Math.max(width, height));
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    ctx.drawImage(picture, 0, 0, canvas.width, canvas.height);
    return new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', GeminiLiveService.LIVE_FRAME_JPEG_QUALITY));
  }

  private setupVideoInput(videoEl: HTMLVideoElement, source: 'browser' | 'server') {
    if (this.videoInterval) clearInterval(this.videoInterval);
    const canvas = document.createElement('canvas');

    const send = async (blob: Blob | null) => {
      if (!blob || !this.connected) return;
      const base64 = await blobToBase64(blob);
      this.sessionPromise?.then(session => {
        if (!this.connected) return;
        try {
          session.sendRealtimeInput({ video: { mimeType: 'image/jpeg', data: base64 } });
        } catch (err) {}
      });
    };

    if (source === 'browser') {
      this.videoInterval = window.setInterval(async () => {
        if (!this.connected || !this.sessionPromise || !videoEl.videoWidth) return;
        send(await GeminiLiveService.frameForGemini(videoEl, videoEl.videoWidth, videoEl.videoHeight, canvas));
      }, GeminiLiveService.LIVE_FRAME_EVERY_MS);
    } else {
      // Server source: the robot's own camera, undistorted by the robot server (GET /camera/image).
      let busy = false;  // a slow fetch must not pile up frames behind it
      this.videoInterval = window.setInterval(async () => {
        if (!this.connected || !this.sessionPromise || busy) return;
        busy = true;
        try {
          const blob = await this.robotBridge.getCameraImage();
          if (!blob || !this.connected) return;
          const bitmap = await createImageBitmap(blob);
          try {
            send(await GeminiLiveService.frameForGemini(bitmap, bitmap.width, bitmap.height, canvas));
          } finally {
            bitmap.close();
          }
        } catch (err) {
        } finally {
          busy = false;
        }
      }, GeminiLiveService.LIVE_FRAME_EVERY_MS);
    }
  }

  /** Is Gemini's voice playing (or queued to play) right now? The navigator's own spoken cues wait for it. */
  public isSpeaking(): boolean {
    return this.queuedSources.length > 0;
  }

  /** Is any voice of Pupper's playing, or did one just stop (Gemini's, or the browser's own speech)? */
  private ownVoiceNow(): boolean {
    const browser = typeof window !== 'undefined' && 'speechSynthesis' in window && window.speechSynthesis.speaking;
    if (this.isSpeaking() || browser) this.lastOwnVoiceAt = Date.now();
    return Date.now() - this.lastOwnVoiceAt < GeminiLiveService.OWN_TAIL_MS;
  }

  /** Something Pupper said out loud (its transcript, or a navigation cue): an echo of it isn't a person talking. */
  public noteOwnWords(text: string): void {
    const now = Date.now();
    this.ownWords = this.ownWords.filter(w => now - w.at < GeminiLiveService.OWN_WORDS_MS);
    this.ownWords.push({ at: now, words: GeminiLiveService.wordsOf(text) });
  }

  private static wordsOf(text: string): string[] {
    return (text.toLowerCase().match(/[a-z0-9']{3,}/g) || []);
  }

  /** Does a transcript mostly repeat what Pupper said in the last OWN_WORDS_MS? */
  private echoesOwn(text: string): boolean {
    const heard = GeminiLiveService.wordsOf(text);
    if (heard.length < 3) return false;
    const said = new Set(this.ownWords.filter(w => Date.now() - w.at < GeminiLiveService.OWN_WORDS_MS).flatMap(w => w.words));
    return heard.filter(w => said.has(w)).length >= 0.7 * heard.length;
  }

  private async playAudioBase64(audioData: string): Promise<void> {
    if (!this.audioContext || !this.analyser) return;
    if (this.audioContext.state === 'suspended') {
      await this.audioContext.resume();
    }
    this.nextStartTime = Math.max(this.nextStartTime, this.audioContext.currentTime);
    const buffer = await decodeAudioData(audioData, this.audioContext);
    const source = this.audioContext.createBufferSource();
    source.buffer = buffer;
    source.connect(this.analyser);
    source.start(this.nextStartTime);
    this.queuedSources.push(source);
    this.nextStartTime += buffer.duration;

    // Streaming callers must be able to enqueue the next chunk immediately;
    // waiting for playback to finish here would recreate full-response latency.
    source.onended = () => {
      this.lastOwnVoiceAt = Date.now();
      const idx = this.queuedSources.indexOf(source);
      if (idx !== -1) {
        this.queuedSources.splice(idx, 1);
      }
    };
  }

  private async synthesizeAndPlaySpeech(text: string): Promise<void> {
    try {
      if (!this.ai) return;
      const configuredModel = this.config.ttsModelName || "gemini-3.1-flash-tts-preview";
      const ttsModel = configuredModel === "gemini-2.5-flash-preview"
        ? "gemini-2.5-flash-preview-tts"
        : configuredModel;
      const supportsStreaming = ttsModel.startsWith("gemini-3.1-");
      this.log("info", "Synthesizing speech via " + ttsModel + (supportsStreaming ? " (streaming)..." : "..."));

      const request: any = {
        model: ttsModel,
        contents: [{ parts: [{ text }] }],
        config: {
          responseModalities: ["AUDIO"],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: {
                voiceName: this.config.voiceName || "Puck",
              }
            }
          }
        }
      };

      let receivedAudio = false;
      if (supportsStreaming) {
        const responseStream = await this.ai.models.generateContentStream(request);
        for await (const chunk of responseStream) {
          const parts = chunk.candidates?.[0]?.content?.parts || [];
          for (const part of parts) {
            const audioData = part.inlineData?.data;
            if (audioData) {
              receivedAudio = true;
              await this.playAudioBase64(audioData);
            }
          }
        }
      } else {
        const response = await this.ai.models.generateContent(request);
        const parts = response.candidates?.[0]?.content?.parts || [];
        for (const part of parts) {
          const audioData = part.inlineData?.data;
          if (audioData) {
            receivedAudio = true;
            await this.playAudioBase64(audioData);
          }
        }
      }

      if (!receivedAudio) {
        console.warn("No audio data returned by TTS model, using browser speech fallback");
        this.speakWithWebSpeech(text);
      }
    } catch (err: any) {
      this.log("error", "TTS error: " + (err.message || err) + ". Using browser speech fallback.");
      this.speakWithWebSpeech(text);
    }
  }

  private speakWithWebSpeech(text: string): void {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      let interval: number | null = null;
      utterance.onstart = () => {
        interval = window.setInterval(() => {
          this.onAudioLevel(0.2 + Math.random() * 0.3);
        }, 100);
      };
      const stopVisual = () => {
        if (interval) clearInterval(interval);
        this.onAudioLevel(0);
      };
      utterance.onend = stopVisual;
      utterance.onerror = stopVisual;
      window.speechSynthesis.speak(utterance);
    }
  }

  /** An event from the robot: show it in the log and give it to Gemini as a turn. */
  private handleRobotEvent(event: RobotEvent) {
    this.log('event', `${event.kind}: ${event.text}`);
    if (!event.for_gemini || !this.connected || !this.sessionPromise) return;
    this.sessionPromise.then(session => {
      if (!this.connected) return;
      try {
        this.robotTurnOpen = true;  // Pupper's own body asked: its answer is always spoken
        session.sendClientContent({ turns: [{ role: 'user', parts: [{ text: event.for_gemini }] }], turnComplete: true });
      } catch (err) {
        // Session may have closed
      }
    });
  }

  private showCaption(text: string, done: boolean) {
    if (this.captionTimer) { clearTimeout(this.captionTimer); this.captionTimer = null; }
    this.caption = text;
    this.onCaption(text || null);
    if (done || !text) {
      this.captionTimer = window.setTimeout(() => { this.caption = ''; this.onCaption(null); }, 5000);
    }
  }

  private async handleMessage(message: LiveServerMessage) {
    // The person's words arrive in pieces; log them once Gemini starts answering or acting.
    const heardPart = (message.serverContent as any)?.inputTranscription?.text;
    if (heardPart) {
      this.heard += heardPart;
      this.heardParts += 1;
      if (this.ownVoiceNow()) this.heardOwnParts += 1;
    }
    if (heardPart && GeminiLiveService.WAKE.test(this.heard)) {
      this.addressedUntil = Date.now() + GeminiLiveService.FOLLOW_UP_MS;
    }
    const mayTalk = this.robotTurnOpen || Date.now() < this.addressedUntil;
    if (this.heard.trim() && (message.toolCall || message.serverContent?.modelTurn || message.serverContent?.turnComplete)) {
      const words = this.heard.trim();
      const own = 2 * this.heardOwnParts >= this.heardParts || this.echoesOwn(words);
      this.heard = '';
      this.heardParts = this.heardOwnParts = 0;
      this.log('user', `Heard${own ? " (Pupper's own voice)" : ''}: ${words}`);
      this.robotBridge.logHeard(words, own);
    }

    // Check for native audio output
    const audioData = message.serverContent?.modelTurn?.parts?.[0]?.inlineData?.data;
    if (audioData && !mayTalk && !this.quietLogged) {
      this.quietLogged = true;
      this.log('info', 'Not addressed as "Pupper": staying quiet');
    }
    if (audioData && mayTalk && this.audioContext && this.analyser) {
      await this.playAudioBase64(audioData);
    }

    // Check for text output (useful for ER2 streaming / text models)
    const textPart = message.serverContent?.modelTurn?.parts?.find((p: any) => p.text)?.text;
    if (textPart) {
      this.log('model', `Text: ${textPart}`);
    }

    // Captions: the transcript of what Pupper says, for people who can't hear it.
    const spoke = (message.serverContent as any)?.outputTranscription?.text;
    if (spoke && mayTalk) this.noteOwnWords(spoke);
    const transcript = mayTalk ? spoke : undefined;
    if (transcript && this.config.captions) {
      this.showCaption(this.caption + transcript, false);
    } else if (textPart && mayTalk && this.config.captions && !isAudioOutputModel(this.config.modelName)) {
      this.showCaption(this.caption + textPart, false);
    }
    if (message.serverContent?.turnComplete && this.caption) {
      this.showCaption(this.caption, true);
    }
    if (message.serverContent?.turnComplete) {
      this.robotTurnOpen = false;
      this.quietLogged = false;
    }

    if (message.toolCall) {
      for (const fc of message.toolCall.functionCalls) {
        this.log('function', `Call: ${fc.name}(${JSON.stringify(fc.args)})`);
        let result: any = { success: true };
        
        try {
          // Helper args
          const args = fc.args as any;

          switch (fc.name) {
            case 'speak':
            case 'say':
            case 'narrate':
              if (isAudioOutputModel(this.config.modelName)) {
                result = { success: false, error: 'Native-audio models must speak through their Live API audio response' };
                break;
              }
              const speechText = args.text || args.message || args.content || '';
              if (speechText) {
                this.log('model', `Pupper: "${speechText}"`);
                await this.synthesizeAndPlaySpeech(speechText);
                result = { success: true, spoken: true, text: speechText };
              } else {
                result = { success: false, error: 'No text provided to speak' };
              }
              break;
            default:
              // Every other tool is defined and run on the robot (the tools in lab/).
              result = await this.robotBridge.callTool(fc.name, args ?? {});
          }
        } catch (e: any) {
          result = { error: e.message };
        }

        this.log(result?.success === false ? 'error' : 'function', `Result: ${fc.name} -> ${result?.message ?? JSON.stringify(result)}`);
        if (this.connected && this.sessionPromise) {
          this.sessionPromise.then(session => {
            if (!this.connected) return;
            try {
              session.sendToolResponse({
                functionResponses: {
                  id: fc.id,
                  name: fc.name,
                  response: { result }
                }
              });
            } catch (err) {
              // Session may have closed between check and send
            }
          });
        }
      }
    }

    if (message.serverContent?.interrupted) {
      this.log('info', 'Model interrupted');
      this.showCaption('', true);
      this.queuedSources.forEach(s => {
        try { s.stop(); } catch (e) {}
      });
      this.queuedSources = [];
      this.nextStartTime = 0;
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
    }
  }

  get isConnected(): boolean {
    return this.connected && this.sessionPromise !== null;
  }

  /**
   * Stop all intervals and null out session/resources.
   * Called both on explicit disconnect and on server-side onclose.
   */
  private cleanup() {
    this.connected = false;
    this.events?.stop();
    this.events = null;
    if (this.captionTimer) { clearTimeout(this.captionTimer); this.captionTimer = null; }
    this.caption = '';
    this.onCaption(null);

    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }

    if (this.inputScriptProcessor) {
      this.inputScriptProcessor.disconnect();
      this.inputScriptProcessor = null;
    }
    if (this.videoInterval) {
      clearInterval(this.videoInterval);
      this.videoInterval = null;
    }
    if (this.volumeInterval) {
      clearInterval(this.volumeInterval);
      this.volumeInterval = null;
    }
    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach(track => track.stop());
      this.mediaStream = null;
    }
    this.analyser = null;
    this.queuedSources = [];
    this.nextStartTime = 0;
  }

  public async disconnect() {
    // Set flag first to stop all in-flight sends immediately
    this.connected = false;
    this.cleanup();

    if (this.audioContext) {
      await this.audioContext.close();
      this.audioContext = null;
    }

    // Critical: Close the session to allow reconnection
    if (this.sessionPromise) {
      try {
        const session = await this.sessionPromise;
        await session.close();
      } catch (e) {
        console.error("Error closing session", e);
      }
    }

    this.sessionPromise = null;
    this.ai = null;
  }

  private log(type: LogEntry['type'], message: string) {
    this.onLog({
      id: Math.random().toString(36),
      timestamp: Date.now(),
      type,
      message
    });
  }
}
