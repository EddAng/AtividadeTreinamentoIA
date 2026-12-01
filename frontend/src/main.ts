import "bootstrap/dist/css/bootstrap.min.css";
import "../styles/theme.css";
import "../styles/layout.css";
import "../styles/meter.css";

import { FruitSelector, FALLBACK_FRUITS } from "./components/fruitSelector";
import { QualityMeter } from "./components/qualityMeter";
import {
  ApiError,
  fetchFruits,
  predictFruitQuality,
  resetPredictionSmoothing,
} from "./services/api";
import { CameraService } from "./services/camera";
import type { FruitItem } from "./types/prediction";

const CAPTURE_INTERVAL_MS = 400;

function getRequiredElement<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Elemento obrigatório não encontrado: #${id}`);
  }
  return el as T;
}

function bootstrapApp(): void {
  const videoEl = getRequiredElement<HTMLVideoElement>("camera-video");
  const overlayEl = getRequiredElement<HTMLElement>("camera-overlay");
  const statusTextEl = getRequiredElement<HTMLElement>("camera-status-text");
  const retryBtnEl = getRequiredElement<HTMLButtonElement>("camera-retry-btn");
  const fruitListEl = getRequiredElement<HTMLElement>("fruit-selector-list");

  const meter = new QualityMeter({
    rootEl: getRequiredElement<HTMLElement>("quality-meter"),
    badgeEl: getRequiredElement<HTMLElement>("meter-badge"),
    messageEl: getRequiredElement<HTMLElement>("meter-message"),
    confidenceEl: getRequiredElement<HTMLElement>("meter-confidence"),
    fillBadEl: getRequiredElement<HTMLElement>("meter-fill-bad"),
    fillGoodEl: getRequiredElement<HTMLElement>("meter-fill-good"),
  });

  let activeFruit: FruitItem | null = null;
  let selectionGeneration = 0;
  let loopTimerId: number | null = null;
  let inFlightController: AbortController | null = null;
  let isPredicting = false;

  const clearScheduledTick = (): void => {
    if (loopTimerId !== null) {
      window.clearTimeout(loopTimerId);
      loopTimerId = null;
    }
  };

  const abortInFlightPrediction = (): void => {
    if (inFlightController) {
      inFlightController.abort();
      inFlightController = null;
    }
    isPredicting = false;
  };

  const scheduleNextCapture = (generation: number): void => {
    clearScheduledTick();
    if (!activeFruit || generation !== selectionGeneration) {
      return;
    }
    loopTimerId = window.setTimeout(() => {
      loopTimerId = null;
      void runPredictionCycle(generation);
    }, CAPTURE_INTERVAL_MS);
  };

  const camera = new CameraService(
    {
      videoEl,
      overlayEl,
      statusTextEl,
      retryBtnEl,
    },
    (cameraState) => {
      if (cameraState === "active" && activeFruit && !isPredicting && loopTimerId === null) {
        meter.render({ kind: "analyzing", fruitName: activeFruit.name });
        void runPredictionCycle(selectionGeneration);
      }
    },
  );

  const runPredictionCycle = async (generation: number): Promise<void> => {
    const fruit = activeFruit;
    if (!fruit || generation !== selectionGeneration || isPredicting) {
      return;
    }

    if (!camera.isReady()) {
      const cameraReady = await camera.start();
      if (!activeFruit || generation !== selectionGeneration) {
        return;
      }
      if (!cameraReady) {
        meter.render({
          kind: "error",
          message: "Libere a câmera para validar a fruta selecionada.",
        });
        return;
      }
    }

    isPredicting = true;
    const controller = new AbortController();
    inFlightController = controller;

    try {
      const frameBlob = await camera.captureSquareJpeg(0.85);
      if (!frameBlob || !activeFruit || generation !== selectionGeneration) {
        return;
      }

      const result = await predictFruitQuality(
        fruit.id,
        frameBlob,
        controller.signal,
      );

      if (!activeFruit || generation !== selectionGeneration) {
        return;
      }

      if (result.status === "good" && result.is_confident) {
        meter.render({ kind: "good", confidence: result.confidence });
      } else if (result.status === "bad" && result.is_confident) {
        meter.render({ kind: "bad", confidence: result.confidence });
      } else {
        meter.render({
          kind: "uncertain",
          fruitId: fruit.id,
          fruitName: fruit.name,
        });
      }
    } catch (error: unknown) {
      if (error instanceof DOMException && error.name === "AbortError") {
        return;
      }
      if (!activeFruit || generation !== selectionGeneration) {
        return;
      }
      const message =
        error instanceof ApiError
          ? error.message
          : "Não foi possível validar a imagem. Tentando novamente...";
      meter.render({ kind: "error", message });
    } finally {
      if (inFlightController === controller) {
        inFlightController = null;
      }
      isPredicting = false;
      if (activeFruit && generation === selectionGeneration && camera.isReady()) {
        scheduleNextCapture(generation);
      }
    }
  };

  const handleFruitSelection = (selected: FruitItem | null): void => {
    const previousFruit = activeFruit;
    selectionGeneration += 1;
    const currentGeneration = selectionGeneration;

    clearScheduledTick();
    abortInFlightPrediction();

    activeFruit = selected;

    if (!selected) {
      meter.render({ kind: "idle" });
      if (previousFruit) {
        void resetPredictionSmoothing(previousFruit.id).catch(() => {
          // Falha silenciosa no reset não deve travar a interface.
        });
      }
      return;
    }

    if (previousFruit && previousFruit.id !== selected.id) {
      void resetPredictionSmoothing(previousFruit.id).catch(() => {
        // Ignora erro transitório ao trocar de fruta.
      });
    }

    meter.render({ kind: "analyzing", fruitName: selected.name });
    void runPredictionCycle(currentGeneration);
  };

  const fruitSelector = new FruitSelector(fruitListEl, handleFruitSelection);

  void fetchFruits()
    .then((fruits) => {
      fruitSelector.setFruits(fruits.length > 0 ? fruits : FALLBACK_FRUITS);
    })
    .catch(() => {
      fruitSelector.setFruits(FALLBACK_FRUITS);
    });

  void camera.start();

  window.addEventListener("beforeunload", () => {
    clearScheduledTick();
    abortInFlightPrediction();
    camera.stop();
  });
}

document.addEventListener("DOMContentLoaded", bootstrapApp);
