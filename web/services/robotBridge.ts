import { GpsState, MoveCommand, RobotEvent, ScreenDisplay, SystemStatus } from "../types";
import { robotBaseUrl } from "../constants";

// This service talks to the Python FastAPI backend running on the robot
class RobotBridge {
  readonly baseUrl: string;

  constructor(baseUrl: string) {
    this.baseUrl = robotBaseUrl(baseUrl);
  }

  private async request(endpoint: string, method: 'GET' | 'POST', body?: any, returnBlob: boolean = false) {
    try {
      const options: RequestInit = {
        method,
        headers: body && method === 'POST' ? { 'Content-Type': 'application/json' } : {},
      };

      if (body && method === 'POST') {
        options.body = JSON.stringify(body);
      }

      const response = await fetch(`${this.baseUrl}${endpoint}`, options);

      if (!response.ok) {
        throw new Error(`robot server returned HTTP ${response.status} for ${endpoint}`);
      }
      
      if (returnBlob) {
        return await response.blob();
      }
      return await response.json();
    } catch (e) {
      // Suppress log spam for polling
      if(endpoint !== '/system/status' && endpoint !== '/camera/image') {
         console.error(`[RobotBridge] Error calling ${endpoint}`, e);
      }
      return { success: false, message: `robot unreachable: ${(e as Error)?.message || e}` };
    }
  }

  async getSystemStatus(): Promise<SystemStatus | null> {
    const res = await this.request('/system/status', 'GET');
    if (res && !res.error) {
      console.log("Returned value from /system/status is", JSON.stringify(res, null, 2));
      return res as SystemStatus;
    }
    return null;
  }
  
  async getCameraImage(): Promise<Blob | null> {
      try {
          const blob = await this.request('/camera/image', 'GET', undefined, true);
          if (blob instanceof Blob) {
              return blob;
          }
      } catch (e) {}
      return null;
  }

  async queueActivateWalking() {
    return this.request('/walking/activate', 'POST');
  }

  async queueDeactivate() {
    return this.request('/walking/deactivate', 'POST');
  }

  async queueMove(cmd: MoveCommand) {
    // Map internal MoveCommand to API MoveVelocityRequest
    const body = {
      forward_backward_velocity: cmd.vx,
      right_left_velocity: cmd.vy,
      turning_velocity: cmd.wz,
      duration: cmd.duration
    };
    return this.request('/move/velocity', 'POST', body);
  }

  async moveDirection(heading: number, speed: number, duration: number) {
    return this.request('/move/direction', 'POST', { heading, speed, duration });
  }

  async queueStop() {
    return this.request('/queue/stop', 'POST');
  }

  async queueWait(duration: number) {
    return this.request('/queue/wait', 'POST', { duration });
  }

  async queueReset() {
    return this.request('/queue/reset', 'POST');
  }

  async immediateStop() {
    return this.request('/stop/immediate', 'POST');
  }

  async queueAnimation(name: string) {
    return this.request('/animation', 'POST', { animation_name: name });
  }

  /** Gemini's system prompt and tool declarations (lab/prompt.md, the tools in lab/). */
  async getTools() {
    return this.request('/tools', 'GET');
  }

  /** Run one of Gemini's tools on the robot. Returns {success, message}. */
  async callTool(name: string, args: Record<string, unknown>) {
    return this.request(`/tools/${encodeURIComponent(name)}`, 'POST', args);
  }

  async getLimits() {
    return this.request('/limits', 'GET');
  }

  async getQueueStatus() {
    return this.request('/queue/status', 'GET');
  }

  async interactiveAction(action: string) {
    return this.request('/interactive_action', 'POST', { action });
  }

  async getInteractiveActions() {
    return this.request('/interactive_actions', 'GET');
  }

  async getAnimations() {
    return this.request('/animations', 'GET');
  }

  async setVolume(volume: number) {
    return this.request('/system/volume', 'POST', { volume });
  }

  async checkMode() {
    return this.request('/system/mode', 'GET');
  }

  /** What Gemini heard, for the robot server's log and wake word (nothing moves). own: Pupper's own voice, heard back. */
  async logHeard(text: string, own = false) {
    return this.request('/heard', 'POST', { text, own });
  }

  async setFollowMode(enabled: boolean) {
    const endpoint = enabled ? '/following/activate' : '/following/deactivate';
    return this.request(endpoint, 'POST');
  }

  async analyzeCamera(prompt: string) {
    return this.request('/camera/analyze', 'POST', { prompt });
  }

  // ---- Accessibility features: events, the screen, hearing

  /** Events since `after` (an id); after=-1 only returns the latest id. Null if unreachable. */
  async getEvents(after: number): Promise<{ events: RobotEvent[]; last: number } | null> {
    const res = await this.request(`/events?after=${after}`, 'GET');
    return res && Array.isArray(res.events) ? res : null;
  }

  /** What is on Pupper's screen right now, or null. */
  async getDisplay(): Promise<ScreenDisplay | null> {
    const res = await this.request('/display', 'GET');
    return res && res.display ? (res.display as ScreenDisplay) : null;
  }

  /** Navigation's GPS and compass (GET /gps), or null when the robot can't be reached. */
  async getGps(): Promise<GpsState | null> {
    const res = await this.request('/gps', 'GET');
    return res && res.status && typeof res.status.state === 'string' ? (res as GpsState) : null;
  }

  /** Pupper is facing north now: recalibrate the compass (POST /gps/facing_north). Moves nothing. */
  async facingNorth(): Promise<{ success: boolean; message: string }> {
    return await this.request('/gps/facing_north', 'POST', {});
  }

  /** What Pupper hears right now (YAMNet's top label), or null for silence or when sound alerts are off. */
  async getHearingNow(): Promise<string | null> {
    const res = await this.request('/hearing/now', 'GET');
    return res && typeof res.label === 'string' ? res.label : null;
  }
}

export default RobotBridge;