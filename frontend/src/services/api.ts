import type {
  FruitItem,
  FruitsResponse,
  HealthResponse,
  PredictionResponse,
  ResetResponse,
} from "../types/prediction";

export class ApiError extends Error {
  public readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function parseErrorMessage(response: Response): Promise<string> {
  try {
    const data: unknown = await response.json();
    if (
      typeof data === "object" &&
      data !== null &&
      "detail" in data &&
      typeof (data as { detail: unknown }).detail === "string"
    ) {
      return (data as { detail: string }).detail;
    }
  } catch {
    // Ignora erro de parse JSON e usa mensagem padrão por código HTTP.
  }

  if (response.status === 400) {
    return "Requisição inválida para validação da fruta.";
  }
  if (response.status === 422) {
    return "Dados incompletos enviados para validação.";
  }
  if (response.status === 503) {
    return "Modelo de classificação indisponível no servidor.";
  }
  return "Não foi possível comunicar com o servidor de validação.";
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch("/api/health", {
    method: "GET",
    signal,
  });

  if (!response.ok) {
    throw new ApiError(await parseErrorMessage(response), response.status);
  }

  return (await response.json()) as HealthResponse;
}

export async function fetchFruits(signal?: AbortSignal): Promise<FruitItem[]> {
  const response = await fetch("/api/fruits", {
    method: "GET",
    signal,
  });

  if (!response.ok) {
    throw new ApiError(await parseErrorMessage(response), response.status);
  }

  const data = (await response.json()) as FruitsResponse;
  return Array.isArray(data.fruits) ? data.fruits : [];
}

export async function predictFruitQuality(
  fruitId: string,
  imageBlob: Blob,
  signal?: AbortSignal,
): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append("fruit", fruitId);
  formData.append("file", imageBlob, "frame.jpg");

  let response: Response;
  try {
    response = await fetch("/api/predict", {
      method: "POST",
      body: formData,
      signal,
    });
  } catch (err: unknown) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new ApiError(
      "Servidor de validação indisponível no momento. Verifique a conexão.",
      0,
    );
  }

  if (!response.ok) {
    throw new ApiError(await parseErrorMessage(response), response.status);
  }

  return (await response.json()) as PredictionResponse;
}

export async function resetPredictionSmoothing(
  fruitId?: string,
): Promise<ResetResponse> {
  const url = fruitId
    ? `/api/predict/reset?fruit=${encodeURIComponent(fruitId)}`
    : "/api/predict/reset";

  const response = await fetch(url, {
    method: "POST",
  });

  if (!response.ok) {
    throw new ApiError(await parseErrorMessage(response), response.status);
  }

  return (await response.json()) as ResetResponse;
}
