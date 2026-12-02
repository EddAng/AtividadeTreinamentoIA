import type { FruitItem } from "../types/prediction";

const APPLE_ICON_SVG = `
<svg class="fruit-btn-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M12 6.2C12 4.6 13.1 3.3 14.7 3" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
  <path d="M12 6.2C10.5 4.8 9 4.5 7.8 4.8" stroke="var(--fruit-leaf)" stroke-width="1.8" stroke-linecap="round"/>
  <path fill="var(--fruit-fill)" d="M12 7.2C10.2 6.6 8.3 6.8 6.9 8.2C5 10.1 5.2 14.1 7 17.2C8.2 19.3 9.7 20.5 11.1 20.1C11.7 19.9 12.3 19.9 12.9 20.1C14.3 20.5 15.8 19.3 17 17.2C18.8 14.1 19 10.1 17.1 8.2C15.7 6.8 13.8 6.6 12 7.2Z" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
</svg>`;

const TOMATO_ICON_SVG = `
<svg class="fruit-btn-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M12 3.5V7.8" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
  <path d="M7.5 6.8C9.1 6.4 10.7 6.9 12 7.8C13.3 6.9 14.9 6.4 16.5 6.8" stroke="var(--fruit-leaf)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M9.6 10.3C10.3 9.1 11.1 8.3 12 7.8C12.9 8.3 13.7 9.1 14.4 10.3" stroke="var(--fruit-leaf)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
  <path fill="var(--fruit-fill)" d="M12 8.2C7.6 8.2 4.8 10.8 4.8 14.3C4.8 17.9 7.8 20.2 12 20.2C16.2 20.2 19.2 17.9 19.2 14.3C19.2 10.8 16.4 8.2 12 8.2Z" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
</svg>`;

const BANANA_ICON_SVG = `
<svg class="fruit-btn-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path fill="var(--fruit-fill)" d="M5 6.5C4.6 12.8 8.6 18.6 17.2 18.8C19 18.8 20.2 18.2 20.8 17.2C16.6 17.4 13.2 15.6 11.4 12.2C10 9.6 9.6 7.4 9.8 5.2" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M5 6.5C6.2 5.4 8.2 4.8 9.8 5.2" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M4.2 4.2L5 6.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
</svg>`;

const ORANGE_ICON_SVG = `
<svg class="fruit-btn-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <circle fill="var(--fruit-fill)" cx="12" cy="13.5" r="7.2" stroke="currentColor" stroke-width="1.8"/>
  <path d="M12 6.3C12 4.9 12.8 3.8 14.2 3.4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
  <path fill="var(--fruit-leaf)" d="M12 6.3C10.8 5.3 9.4 5.1 8.2 5.5C9 6.7 10.4 7.2 12 6.3Z" stroke="var(--fruit-leaf)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
</svg>`;

const GENERIC_FRUIT_ICON_SVG = `
<svg class="fruit-btn-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <circle fill="var(--fruit-fill)" cx="12" cy="13.5" r="6.5" stroke="currentColor" stroke-width="1.8"/>
  <path d="M12 7C12 5 13.2 3.6 15 3" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
</svg>`;

const ICON_MAP: Record<string, string> = {
  apple: APPLE_ICON_SVG,
  tomato: TOMATO_ICON_SVG,
  banana: BANANA_ICON_SVG,
  orange: ORANGE_ICON_SVG,
};

export const FALLBACK_FRUITS: FruitItem[] = [
  {
    id: "maca",
    name: "Maçã",
    icon: "apple",
    enabled: true,
  },
  {
    id: "tomate",
    name: "Tomate",
    icon: "tomato",
    enabled: true,
  },
  {
    id: "banana",
    name: "Banana",
    icon: "banana",
    enabled: true,
  },
  {
    id: "laranja",
    name: "Laranja",
    icon: "orange",
    enabled: true,
  },
];

export class FruitSelector {
  private readonly containerEl: HTMLElement;
  private readonly onSelectionChange: (fruit: FruitItem | null) => void;

  private fruits: FruitItem[] = [];
  private selectedFruitId: string | null = null;
  private readonly buttons = new Map<string, HTMLButtonElement>();

  constructor(
    containerEl: HTMLElement,
    onSelectionChange: (fruit: FruitItem | null) => void,
  ) {
    this.containerEl = containerEl;
    this.onSelectionChange = onSelectionChange;
    this.setFruits(FALLBACK_FRUITS);
  }

  public getSelectedFruit(): FruitItem | null {
    if (!this.selectedFruitId) {
      return null;
    }
    return this.fruits.find((item) => item.id === this.selectedFruitId) ?? null;
  }

  public setFruits(fruits: FruitItem[]): void {
    this.fruits = fruits.length > 0 ? fruits : FALLBACK_FRUITS;

    if (
      this.selectedFruitId &&
      !this.fruits.some(
        (item) => item.id === this.selectedFruitId && item.enabled,
      )
    ) {
      this.selectedFruitId = null;
      this.onSelectionChange(null);
    }

    this.render();
  }

  public clearSelection(): void {
    if (this.selectedFruitId === null) {
      return;
    }
    this.selectedFruitId = null;
    this.syncButtonStates();
    this.onSelectionChange(null);
  }

  private render(): void {
    this.containerEl.replaceChildren();
    this.buttons.clear();

    for (const fruit of this.fruits) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "btn fruit-btn";
      button.dataset.fruitId = fruit.id;
      button.dataset.fruitIcon = fruit.icon;
      button.disabled = !fruit.enabled;

      const isSelected = fruit.enabled && fruit.id === this.selectedFruitId;
      button.setAttribute("aria-pressed", isSelected ? "true" : "false");
      if (isSelected) {
        button.classList.add("is-selected");
      }

      const iconWrap = document.createElement("span");
      iconWrap.className = "d-inline-flex align-items-center";
      iconWrap.innerHTML = ICON_MAP[fruit.icon] ?? GENERIC_FRUIT_ICON_SVG;

      const labelWrap = document.createElement("span");
      labelWrap.className = "d-flex flex-column align-items-start text-start";

      const titleSpan = document.createElement("span");
      titleSpan.textContent = fruit.name;
      labelWrap.appendChild(titleSpan);

      if (!fruit.enabled) {
        const soonSpan = document.createElement("span");
        soonSpan.className = "fruit-btn-sub";
        soonSpan.textContent = "Em breve";
        labelWrap.appendChild(soonSpan);
      }

      button.appendChild(iconWrap);
      button.appendChild(labelWrap);

      button.addEventListener("click", () => {
        this.handleToggle(fruit);
      });

      this.containerEl.appendChild(button);
      this.buttons.set(fruit.id, button);
    }
  }

  private handleToggle(fruit: FruitItem): void {
    if (!fruit.enabled) {
      return;
    }

    if (this.selectedFruitId === fruit.id) {
      this.selectedFruitId = null;
      this.syncButtonStates();
      this.onSelectionChange(null);
      return;
    }

    this.selectedFruitId = fruit.id;
    this.syncButtonStates();
    this.onSelectionChange(fruit);
  }

  private syncButtonStates(): void {
    for (const [fruitId, button] of this.buttons.entries()) {
      const isSelected = fruitId === this.selectedFruitId;
      button.setAttribute("aria-pressed", isSelected ? "true" : "false");
      button.classList.toggle("is-selected", isSelected);
    }
  }
}
