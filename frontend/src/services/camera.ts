import type { CameraState } from "../types/prediction";

export interface CameraElements {
  videoEl: HTMLVideoElement;
  overlayEl: HTMLElement;
  statusTextEl: HTMLElement;
  retryBtnEl: HTMLButtonElement;
}

const MAX_CAPTURE_SIZE = 640;

export class CameraService {
  private readonly videoEl: HTMLVideoElement;
  private readonly overlayEl: HTMLElement;
  private readonly statusTextEl: HTMLElement;
  private readonly retryBtnEl: HTMLButtonElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly onStateChange?: (state: CameraState) => void;

  private stream: MediaStream | null = null;
  private state: CameraState = "requesting";
  private startPromise: Promise<boolean> | null = null;

  constructor(
    elements: CameraElements,
    onStateChange?: (state: CameraState) => void,
  ) {
    this.videoEl = elements.videoEl;
    this.overlayEl = elements.overlayEl;
    this.statusTextEl = elements.statusTextEl;
    this.retryBtnEl = elements.retryBtnEl;
    this.canvas = document.createElement("canvas");
    this.onStateChange = onStateChange;

    this.retryBtnEl.addEventListener("click", () => {
      void this.start();
    });
  }

  public getState(): CameraState {
    return this.state;
  }

  public isReady(): boolean {
    return (
      this.state === "active" &&
      this.stream !== null &&
      this.videoEl.videoWidth > 0 &&
      this.videoEl.videoHeight > 0
    );
  }

  public async start(): Promise<boolean> {
    if (this.state === "active" && this.stream !== null) {
      return true;
    }
    if (this.startPromise) {
      return this.startPromise;
    }

    this.startPromise = this.requestCameraStream().finally(() => {
      this.startPromise = null;
    });

    return this.startPromise;
  }

  public stop(): void {
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    this.videoEl.srcObject = null;
  }

  public async captureSquareJpeg(quality = 0.85): Promise<Blob | null> {
    if (!this.isReady()) {
      return null;
    }

    const vw = this.videoEl.videoWidth;
    const vh = this.videoEl.videoHeight;
    if (vw <= 0 || vh <= 0) {
      return null;
    }

    const side = Math.min(vw, vh);
    const sx = Math.floor((vw - side) / 2);
    const sy = Math.floor((vh - side) / 2);
    const targetSize = Math.min(side, MAX_CAPTURE_SIZE);

    this.canvas.width = targetSize;
    this.canvas.height = targetSize;

    const ctx = this.canvas.getContext("2d");
    if (!ctx) {
      return null;
    }

    ctx.drawImage(
      this.videoEl,
      sx,
      sy,
      side,
      side,
      0,
      0,
      targetSize,
      targetSize,
    );

    return new Promise<Blob | null>((resolve) => {
      this.canvas.toBlob(
        (blob) => {
          resolve(blob);
        },
        "image/jpeg",
        quality,
      );
    });
  }

  private async requestCameraStream(): Promise<boolean> {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      this.updateOverlay(
        "unavailable",
        "Câmera indisponível neste navegador ou endereço. Acesse por http://localhost:8080 ou HTTPS.",
        false,
      );
      return false;
    }

    this.updateOverlay(
      "requesting",
      "Solicitando permissão da câmera no navegador...",
      false,
    );

    try {
      const stream = await this.acquireMediaStream();
      this.stop();
      this.stream = stream;
      this.videoEl.srcObject = stream;

      await this.waitForVideoReady();

      this.state = "active";
      this.overlayEl.classList.add("is-hidden");
      this.retryBtnEl.classList.add("d-none");
      this.onStateChange?.("active");
      return true;
    } catch (error: unknown) {
      this.handleCameraError(error);
      return false;
    }
  }

  private async acquireMediaStream(): Promise<MediaStream> {
    try {
      return await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false,
      });
    } catch (error: unknown) {
      const errName = error instanceof DOMException ? error.name : "";
      if (errName === "NotAllowedError" || errName === "PermissionDeniedError") {
        throw error;
      }
      return await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      });
    }
  }

  private async waitForVideoReady(): Promise<void> {
    if (this.videoEl.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      await new Promise<void>((resolve) => {
        const onReady = (): void => {
          this.videoEl.removeEventListener("loadeddata", onReady);
          this.videoEl.removeEventListener("loadedmetadata", onReady);
          resolve();
        };
        this.videoEl.addEventListener("loadeddata", onReady);
        this.videoEl.addEventListener("loadedmetadata", onReady);
      });
    }

    try {
      await this.videoEl.play();
    } catch {
      // Alguns navegadores já iniciam o autoplay silencioso automaticamente.
    }
  }

  private handleCameraError(error: unknown): void {
    const errName = error instanceof DOMException ? error.name : "";

    if (errName === "NotAllowedError" || errName === "PermissionDeniedError") {
      this.updateOverlay(
        "denied",
        "Permissão da câmera negada. Libere o acesso à câmera nas configurações do navegador e tente novamente.",
        true,
      );
      return;
    }

    if (errName === "NotFoundError" || errName === "DevicesNotFoundError") {
      this.updateOverlay(
        "unavailable",
        "Nenhuma câmera foi encontrada neste dispositivo.",
        true,
      );
      return;
    }

    if (errName === "NotReadableError" || errName === "TrackStartError") {
      this.updateOverlay(
        "unavailable",
        "A câmera está sendo usada por outro aplicativo. Feche-o e tente novamente.",
        true,
      );
      return;
    }

    this.updateOverlay(
      "unavailable",
      "Não foi possível acessar a câmera no momento. Verifique as permissões do navegador.",
      true,
    );
  }

  private updateOverlay(
    nextState: CameraState,
    message: string,
    showRetry: boolean,
  ): void {
    this.state = nextState;
    this.statusTextEl.textContent = message;
    this.overlayEl.classList.remove("is-hidden");
    this.retryBtnEl.classList.toggle("d-none", !showRetry);
    this.onStateChange?.(nextState);
  }
}
