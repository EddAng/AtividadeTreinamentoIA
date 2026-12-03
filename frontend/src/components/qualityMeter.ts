import type { MeterState } from "../types/prediction";

export interface QualityMeterElements {
  rootEl: HTMLElement;
  badgeEl: HTMLElement;
  messageEl: HTMLElement;
  confidenceEl: HTMLElement;
  fillBadEl: HTMLElement;
  fillGoodEl: HTMLElement;
}

const STATE_CLASSES = [
  "is-idle",
  "is-analyzing",
  "is-uncertain",
  "is-good",
  "is-bad",
  "is-error",
] as const;

export class QualityMeter {
  private readonly rootEl: HTMLElement;
  private readonly badgeEl: HTMLElement;
  private readonly messageEl: HTMLElement;
  private readonly confidenceEl: HTMLElement;
  private readonly fillBadEl: HTMLElement;
  private readonly fillGoodEl: HTMLElement;

  constructor(elements: QualityMeterElements) {
    this.rootEl = elements.rootEl;
    this.badgeEl = elements.badgeEl;
    this.messageEl = elements.messageEl;
    this.confidenceEl = elements.confidenceEl;
    this.fillBadEl = elements.fillBadEl;
    this.fillGoodEl = elements.fillGoodEl;

    this.render({ kind: "idle" });
  }

  public render(state: MeterState): void {
    for (const cls of STATE_CLASSES) {
      this.rootEl.classList.remove(cls);
    }

    switch (state.kind) {
      case "idle": {
        this.rootEl.classList.add("is-idle");
        this.badgeEl.textContent = "Aguardando";
        this.messageEl.textContent =
          "Selecione uma fruta ao lado para validar a qualidade";
        this.setConfidence(null);
        this.setBars(0, 0);
        break;
      }
      case "analyzing": {
        this.rootEl.classList.add("is-analyzing");
        this.badgeEl.textContent = "Analisando";
        this.messageEl.textContent = `Analisando ${state.fruitName}...`;
        this.setConfidence(null);
        this.setBars(0, 0);
        break;
      }
      case "uncertain": {
        this.rootEl.classList.add("is-uncertain");
        this.badgeEl.textContent = "Incerto";
        this.messageEl.textContent = this.formatUncertainMessage(
          state.fruitId,
          state.fruitName,
        );
        this.setConfidence(null);
        this.setBars(0, 0);
        break;
      }
      case "good": {
        const pct = this.toPercent(state.confidence);
        this.rootEl.classList.add("is-good");
        this.badgeEl.textContent = "Boa";
        this.messageEl.textContent = "Fruta Boa";
        this.setConfidence(`${pct}%`);
        this.setBars(0, pct);
        break;
      }
      case "bad": {
        const pct = this.toPercent(state.confidence);
        this.rootEl.classList.add("is-bad");
        this.badgeEl.textContent = "Ruim";
        this.messageEl.textContent = "Fruta Ruim";
        this.setConfidence(`${pct}%`);
        this.setBars(pct, 0);
        break;
      }
      case "error": {
        this.rootEl.classList.add("is-error");
        this.badgeEl.textContent = "Aviso";
        this.messageEl.textContent = state.message;
        this.setConfidence(null);
        this.setBars(0, 0);
        break;
      }
    }
  }

  private formatUncertainMessage(fruitId: string, fruitName: string): string {
    if (fruitId === "maca") {
      return "Posicione a maçã na câmera (leitura incerta)";
    }
    if (fruitId === "tomate") {
      return "Posicione o tomate na câmera (leitura incerta)";
    }
    return `Posicione a fruta (${fruitName}) na câmera (leitura incerta)`;
  }

  private setConfidence(value: string | null): void {
    if (value === null) {
      this.confidenceEl.textContent = "";
      this.confidenceEl.classList.add("d-none");
      return;
    }
    this.confidenceEl.textContent = value;
    this.confidenceEl.classList.remove("d-none");
  }

  private setBars(badPercent: number, goodPercent: number): void {
    this.fillBadEl.style.width = `${badPercent}%`;
    this.fillGoodEl.style.width = `${goodPercent}%`;
  }

  private toPercent(confidence: number): number {
    const clamped = Math.max(0, Math.min(1, confidence));
    return Math.round(clamped * 100);
  }
}
