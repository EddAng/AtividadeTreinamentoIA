# Regras da Aplicação — If fruta boa

> **Aplicação:** `If fruta boa`  
> **Domínio:** Validador visual de qualidade de frutas para verdureira  
> **Tipo:** Aplicação web de tela única, sem autenticação/login  
> **Stack obrigatória:** **Python** (FastAPI + TensorFlow/Keras para validação do modelo treinado), **Bootstrap 5 + TypeScript** (página web com Vite) e **Docker + Docker Compose** (execução containerizada completa)

---

## 1. Visão Geral e Restrições de Escopo

1. **Tela única obrigatória:** toda a experiência do usuário acontece em uma única página (`frontend/index.html`). Não deve existir roteamento multipágina, menu lateral, modal complexo ou fluxos secundários.
2. **Sem tela de login:** é **proibido** criar autenticação, login, cadastro de usuários, sessão de conta ou controle de permissões de usuário.
3. **Objetivo principal:** permitir que uma pessoa em uma verdureira visualize a câmera no navegador, selecione a fruta desejada (atualmente **Maçã** e **Tomate**) nos botões à direita da câmera e acompanhe em tempo real, no medidor abaixo da câmera, se a fruta está **Boa** ou **Ruim** com base nos modelos já treinados (`maca.h5`, `tomate.h5` e `labels.txt`).
4. **Abertura para futuras frutas:** a arquitetura (tanto no back-end Python quanto no front-end TypeScript) deve ser orientada a um registro de frutas. O sistema **somente deve executar a validação quando uma fruta estiver selecionada**, deixando o projeto pronto para receber novas frutas no futuro sem quebrar o layout nem a API.
5. **Execução containerizada obrigatória (Docker):** toda a aplicação e todas as ferramentas necessárias (Python, TensorFlow/Keras, FastAPI, Node.js, TypeScript, Vite e Nginx) devem rodar em **contêineres Docker** orquestrados por `docker-compose.yml`, eliminando a necessidade de baixar ou instalar essas ferramentas manualmente no computador hospedeiro (exigindo apenas Docker com Docker Compose).

---

## 2. Artefatos do Modelo Existentes (Somente Leitura)

Os seguintes arquivos existirão na raiz do projeto e devem ser consumidos diretamente pelo back-end Python **sem jamais serem modificados ou retreinados**:

| Arquivo | Função | Regra Obrigatória |
| :--- | :--- | :--- |
| `maca.h5` | Modelo Keras/Teachable Machine já treinado para maçã (entrada `[None, 224, 224, 3]`, `float32`, contendo camadas `DepthwiseConv2D`). | **Somente leitura.** Carregar uma única vez na inicialização da aplicação. |
| `tomate.h5` | Modelo Keras/Teachable Machine já treinado para tomate (entrada `[None, 224, 224, 3]`, `float32`, contendo camadas `DepthwiseConv2D`). | **Somente leitura.** Carregar uma única vez na inicialização da aplicação. |
| `labels.txt` | Rótulos das classes treinadas (ex.: `0 Boa`, `1 Ruim`). | **Somente leitura e leitura dinâmica obrigatória.** Nunca fixar os nomes das classes manualmente no código. |

- Todos os caminhos para `maca.h5`, `tomate.h5` e `labels.txt` devem ser resolvidos com `pathlib.Path` em relação à raiz do repositório, suportando sobrescrita opcional por variáveis de ambiente (`MODEL_PATH`, `TOMATE_MODEL_PATH` e `LABELS_PATH`) para integração limpa com volumes Docker.
- Na execução em Docker, `maca.h5`, `tomate.h5` e `labels.txt` devem ser montados como **volumes somente leitura (`:ro`)** no contêiner do back-end, nunca embutidos de forma mutável nem alterados pelo contêiner.
- Se algum dos arquivos estiver ausente na inicialização ou durante uma requisição, o back-end deve responder com mensagem de erro clara (HTTP `503 Service Unavailable`) sem encerrar abruptamente com stack trace bruto para o usuário.

---

## 3. Regras de Interface, Layout e Identidade Visual

### 3.1. Tema Visual ("Verdureira Simplista sem Cores Fortes")

A página deve transmitir leveza, limpeza e identidade de verdureira/feira orgânica, utilizando **cores suaves e dessaturadas**. É **proibido** utilizar cores neon, saturadas ou contrastes agressivos (como `#00FF00` ou `#FF0000`).

| Elemento / Token CSS | Cor Recomendada | Uso |
| :--- | :--- | :--- |
| `--color-bg` | `#F7F8F4` | Fundo geral da página (linho/off-white suave) |
| `--color-surface` | `#FFFFFF` | Cartões, moldura da câmera e contêiner do medidor |
| `--color-topbar-bg` | `#EEF3EC` | Fundo suave da Top Bar com tema de verdureira |
| `--color-border` | `#DCE3D8` | Bordas discretas e divisórias |
| `--color-brand` | `#4A7C59` | Nome **`If fruta boa`** na Top Bar (verde suave, não forte) |
| `--color-text` | `#2F3A32` | Texto principal legível |
| `--color-text-muted` | `#6C786F` | Textos auxiliares e instruções discretas |
| `--color-good` | `#5B8A67` | Indicador suave de **Fruta Boa** |
| `--color-good-soft` | `#E6F0E8` | Fundo suave de destaque para **Fruta Boa** |
| `--color-bad` | `#C46D5E` | Indicador suave de **Fruta Ruim** |
| `--color-bad-soft` | `#F6E6E3` | Fundo suave de destaque para **Fruta Ruim** |
| `--color-neutral` | `#8F968C` | Estado neutro, aguardando seleção ou leitura incerta |

### 3.2. Top Bar Única

- Deve existir **somente uma Top Bar** no topo da página, construída com Bootstrap (`navbar`), mantendo aparência limpa e temática de verdureira (por exemplo, um ícone minimalista de folha ao lado do nome).
- Deve exibir o nome exato **`If fruta boa`** em verde suave (`--color-brand`, sem tom forte/gritante).
- Não deve conter links de navegação, botões de login, barra de busca ou menus suspensos.

### 3.3. Estrutura da Tela Única

```text
+-------------------------------------------------------------------+
|  [ícone folha]  If fruta boa                            (Top Bar) |
+-------------------------------------------------------------------+
|                                                                   |
|                  +---------------------------+   +-------------+  |
|                  |                           |   |   (maçã)    |  |
|                  |      CÂMERA CENTRAL       |   |    Maçã     |  |
|                  |      (quadrado 1:1)       |   | [Selecionar]|  |
|                  |                           |   +-------------+  |
|                  +---------------------------+                    |
|                                                                   |
|                  +---------------------------+                    |
|                  |   Medidor de Qualidade    |                    |
|                  | [==== Fruta Boa | Ruim =] |                    |
|                  | Resultado: Fruta Boa 92%  |                    |
|                  +---------------------------+                    |
+-------------------------------------------------------------------+
```

### 3.4. Câmera Central e Permissão no Navegador

1. **Formato e posição:** a câmera deve ficar centralizada na área principal dentro de um contêiner **quadrado (`aspect-ratio: 1 / 1`)**, com cantos suavemente arredondados, borda discreta e vídeo preenchido sem distorção (`object-fit: cover`).
2. **Solicitação de permissão obrigatória:**
   - Ao abrir a página (ou via ação clara e imediata de ativação), o navegador deve solicitar a permissão de uso da câmera via `navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } })` (com fallback automático para câmera padrão caso `facingMode` não esteja disponível).
   - O front-end deve tratar e exibir mensagens amigáveis para todos os estados:
     - **Solicitando permissão:** instrução breve orientando o usuário a permitir a câmera no navegador.
     - **Permissão concedida:** stream de vídeo ao vivo no quadrado central.
     - **Permissão negada:** aviso claro explicando como liberar o acesso à câmera e botão para tentar novamente.
     - **Câmera indisponível / contexto inseguro:** aviso claro quando não houver dispositivo de vídeo ou quando o navegador bloquear acesso fora de `localhost`/HTTPS.

### 3.5. Botão Lateral Direito — Seleção da Maçã

1. **Posicionamento:** posicionado **à direita** do quadrado da câmera em telas desktop e tablet (com empilhamento limpo apenas em telas mobile muito estreitas, mantendo-o imediatamente associado à câmera).
2. **Aparência:** botão Bootstrap estilizado com tema suave, contendo um **ícone minimalista de maçã** (SVG limpo) e o texto **`Maçã`**.
3. **Comportamento de seleção (regra obrigatória):**
   - Ao carregar a página, **nenhuma fruta vem selecionada** e **nenhuma validação é enviada ao back-end**.
   - Quando o usuário clica no botão da **Maçã**, o botão entra em estado selecionado (`aria-pressed="true"`, destaque em verde suave) e inicia a validação da maçã usando frames da câmera.
   - Se a câmera ainda não tiver permissão concedida ao selecionar a maçã, o sistema deve orientar/solicitar a permissão da câmera antes de enviar frames.
   - Clicar novamente no botão da **Maçã** desseleciona a fruta, interrompe imediatamente o envio de frames, chama o reset da suavização e retorna o medidor ao estado de espera.
4. **Extensibilidade:** o contêiner lateral deve renderizar os botões a partir da lista de frutas suportadas (consumida de `GET /api/fruits`, com fallback seguro para `Maçã`), garantindo que novas frutas possam ser adicionadas no futuro sem alterar o layout principal.

### 3.6. Medidor de Qualidade Abaixo da Câmera

1. **Posicionamento:** posicionado diretamente **abaixo do quadrado da câmera**, alinhado à mesma largura visual do quadro de vídeo.
2. **Estados obrigatórios:**
   - **Sem fruta selecionada (inativo):** exibe mensagem clara (`Selecione uma fruta ao lado para validar a qualidade`) e medidor em estado neutro.
   - **Fruta selecionada / analisando:** exibe feedback discreto de avaliação ativa e, se a confiança ficar abaixo do limiar mínimo (`0.55`), exibe `Posicione a maçã na câmera (leitura incerta)`.
   - **Fruta Boa:** destaca **`Fruta Boa`** em verde suave (`--color-good`), exibe a porcentagem de confiança (ex.: `92%`) e posiciona/preenche o medidor visual no lado positivo.
   - **Fruta Ruim:** destaca **`Fruta Ruim`** em terracota suave (`--color-bad`), exibe a porcentagem de confiança e posiciona/preenche o medidor visual no lado negativo.
3. **Acessibilidade:** o medidor deve utilizar `role="status"` e `aria-live="polite"` para atualização acessível sem poluição visual.

---

## 4. Regras de Pré-processamento e Inferência (Python)

Para garantir fidelidade total ao treinamento dos modelos `maca.h5` e `tomate.h5` (Teachable Machine):

1. **Decodificação da imagem recebida:** abrir o arquivo enviado com `Pillow` (`PIL.Image`) e converter obrigatoriamente para `RGB`.
2. **Recorte quadrado central (*center crop*):** extrair o maior quadrado central sem distorcer a proporção da fruta.
3. **Redimensionamento:** redimensionar para `224 x 224` usando `Image.Resampling.LANCZOS`.
4. **Normalização:** converter para `np.float32` e normalizar para o intervalo `[-1.0, 1.0]`:
   ```python
   normalized = (image_array / 127.5) - 1.0
   tensor = np.expand_dims(normalized, axis=0)  # shape: (1, 224, 224, 3)
   ```
5. **Compatibilidade Keras 3 / TensorFlow:**
   - Carregar `maca.h5` e `tomate.h5` com `compile=False`.
   - Tratar a incompatibilidade conhecida de modelos Teachable Machine no Keras 3 envolvendo `DepthwiseConv2D` com o argumento legado `groups=1`, usando `custom_objects` compatível (ou fallback estruturado de carregamento de pesos HDF5).
6. **Desempenho e estabilidade:**
   - Executar inferência direta (`model(tensor, training=False)`) em vez de `model.predict(...)` a cada requisição para reduzir latência e uso de memória.
   - Aplicar suavização por média móvel dos últimos `N` frames (padrão `N = 5`) por fruta/sessão, com suporte a reinicialização (`POST /api/predict/reset`) quando o usuário desselecionar ou trocar de fruta.
   - Aplicar limiar configurável de confiança mínima (padrão `0.55`) para definir `is_confident`.
7. **Registro extensível de frutas (`backend/app/fruits.py`):**
   - Mapear identificadores de fruta para suas configurações de modelo e rótulos (`"maca"` → `maca.h5` e `labels.txt`; `"tomate"` → `tomate.h5` e `labels.txt`).
   - Rejeitar com HTTP `400 Bad Request` qualquer `fruit` não registrado/não suportado.

---

## 5. Contrato de API (Back-end Python ↔ Front-end TypeScript)

O back-end Python (`FastAPI`) deve expor os seguintes endpoints sob o prefixo `/api`, com CORS configurado para o ambiente de desenvolvimento do front-end (`Vite`):

### 5.1. `GET /api/health`
Verifica se o serviço está ativo e se `maca.h5`, `tomate.h5` e `labels.txt` foram carregados com sucesso.

- **Resposta `200 OK`:**
  ```json
  {
    "status": "ok",
    "model_loaded": true,
    "labels_count": 2
  }
  ```

### 5.2. `GET /api/fruits`
Lista as frutas disponíveis para seleção no painel lateral direito.

- **Resposta `200 OK`:**
  ```json
  {
    "fruits": [
      {
        "id": "maca",
        "name": "Maçã",
        "icon": "apple",
        "enabled": true
      },
      {
        "id": "tomate",
        "name": "Tomate",
        "icon": "tomato",
        "enabled": true
      }
    ]
  }
  ```

### 5.3. `POST /api/predict`
Valida a qualidade da fruta selecionada a partir de um frame capturado da câmera.

- **Requisição:** `multipart/form-data`
  - `fruit` (`string`, obrigatório): identificador da fruta selecionada (ex.: `"maca"`).
  - `file` (`UploadFile`, obrigatório): imagem capturada da câmera (`image/jpeg`, `image/png` ou `image/webp`, tamanho máximo recomendado de `5 MB`).
- **Resposta `200 OK`:**
  ```json
  {
    "fruit": "maca",
    "label": "Boa",
    "status": "good",
    "confidence": 0.92,
    "is_confident": true,
    "scores": [
      { "label": "Boa", "probability": 0.92 },
      { "label": "Ruim", "probability": 0.08 }
    ]
  }
  ```
  - Valores permitidos para `status`: `"good"` (fruta boa), `"bad"` (fruta ruim) ou `"uncertain"` (quando `is_confident` for `false`).
- **Erros padronizados:**
  - `400 Bad Request`: fruta inválida/não selecionada ou imagem corrompida/formato não suportado.
  - `422 Unprocessable Entity`: campos obrigatórios ausentes.
  - `503 Service Unavailable`: modelo (`maca.h5` / `tomate.h5`) ou `labels.txt` indisponível.

### 5.4. `POST /api/predict/reset`
Reinicia a janela de suavização da média móvel (chamado pelo front-end ao desselecionar a fruta ou ao trocar de fruta).

- **Resposta `200 OK`:**
  ```json
  {
    "status": "reset"
  }
  ```

### 5.5. Regra de Cadência e Concorrência no Front-end
- Com uma fruta selecionada e a câmera ativa, o front-end captura um frame quadrado via `<canvas>` (JPEG qualidade ~`0.85`) em intervalo controlado (padrão `400 ms`).
- **Controle de fila obrigatório:** nunca disparar uma nova requisição `POST /api/predict` enquanto a requisição anterior ainda estiver pendente (evitar sobrecarga no back-end).
- Ao desselecionar a fruta, cancelar imediatamente o ciclo de envio (`AbortController` / flag de estado) e ignorar eventuais respostas atrasadas.

---

## 6. Execução com Docker e Contêineres

A aplicação deve subir integralmente em **Docker** via `docker-compose.yml` na raiz do repositório, provendo tanto as ferramentas necessárias (Python, TensorFlow/Keras, FastAPI, Node.js, TypeScript, Vite e Nginx) quanto os próprios contêineres da aplicação, sem exigir instalação local dessas ferramentas na máquina hospedeira.

### 6.1. Serviços Obrigatórios (`docker-compose.yml`)

1. **Serviço `backend` (`backend/Dockerfile`):**
   - Imagem base `python:3.11-slim` (compatível com rodas oficiais de TensorFlow/Keras sem compilação manual).
   - Instala as dependências listadas em `backend/requirements.txt` dentro da imagem e executa a API FastAPI com `uvicorn` na porta `8000` (`0.0.0.0:8000`).
   - Monta os artefatos da raiz do repositório como **volumes somente leitura (`:ro`)**:
     - `./maca.h5:/app/maca.h5:ro`
     - `./tomate.h5:/app/tomate.h5:ro`
     - `./labels.txt:/app/labels.txt:ro`
   - Define variáveis de ambiente `MODEL_PATH=/app/maca.h5`, `TOMATE_MODEL_PATH=/app/tomate.h5` e `LABELS_PATH=/app/labels.txt`.
   - Expõe `8000:8000` (opcionalmente para inspeção/diagnóstico) e define `healthcheck` consultando `GET http://localhost:8000/api/health`.
2. **Serviço `frontend` (`frontend/Dockerfile` + `frontend/nginx.conf`):**
   - **Build *multi-stage* obrigatório:**
     - **Estágio 1 (`builder` — `node:20-alpine`):** instala dependências (`npm ci`), executa verificação de tipos (`npx tsc --noEmit`) e gera o bundle de produção (`npm run build`).
     - **Estágio 2 (`runtime` — `nginx:alpine`):** serve somente os arquivos estáticos compilados na porta `80`, publicada no host em **`http://localhost:8080`** (`8080:80`).
   - **Proxy reverso em `frontend/nginx.conf`:** encaminha todas as requisições `/api/` para `http://backend:8000/api/` pela rede interna do Docker, com `client_max_body_size 6m;` (alinhado ao limite de `5 MB` de imagem em `POST /api/predict`).
   - O front-end deve consumir rotas relativas (`/api/...`) em `services/api.ts`, funcionando de forma idêntica tanto no proxy do Nginx (Docker) quanto no proxy do Vite.
   - `depends_on` configurado para aguardar o serviço `backend` saudável (`condition: service_healthy`).
3. **Contexto seguro para câmera no navegador:**
   - A publicação padrão em `http://localhost:8080` garante contexto seguro nos navegadores modernos para o funcionamento obrigatório de `navigator.mediaDevices.getUserMedia` sem exigir certificados locais manuais.
4. **Higiene de build (`.dockerignore`):**
   - Manter `.dockerignore` excluindo `.git`, `.venv`, `__pycache__`, `node_modules`, `dist` e arquivos temporários para manter o build rápido e limpo.

### 6.2. Comandos Padronizados (Sem Instalação Local)

- **Construir e subir toda a aplicação:**
  ```bash
  docker compose up --build
  ```
- **Subir reutilizando imagens já construídas:**
  ```bash
  docker compose up
  ```
- **Encerrar os contêineres:**
  ```bash
  docker compose down
  ```
- **Executar testes do back-end dentro do contêiner:**
  ```bash
  docker compose run --rm backend pytest
  ```

---

## 7. Estrutura de Pastas e Separação de Arquivos

É **obrigatório** manter separação clara entre a orquestração Docker (raiz), o back-end Python (`backend/`), a estrutura da página (`frontend/index.html`), os estilos CSS (`frontend/styles/`) e a lógica TypeScript (`frontend/src/`). Não misturar CSS inline no HTML nem lógica de inferência fora de `backend/`.

```text
AtividadeTreinamentoIA/
├── maca.h5                         # Modelo treinado da maçã (somente leitura)
├── tomate.h5                       # Modelo treinado do tomate (somente leitura)
├── labels.txt                      # Rótulos existentes (somente leitura)
├── rules.md                        # Este documento de regras
├── AGENTS.md                       # Configuração dos agentes (Python Dev e Web Dev)
├── docker-compose.yml              # Orquestração única dos contêineres backend e frontend
├── .dockerignore                   # Exclusões de contexto de build Docker
│
├── backend/                        # Back-end Python (FastAPI + Keras)
│   ├── Dockerfile                  # Contêiner Python 3.11-slim + FastAPI/Uvicorn
│   ├── requirements.txt            # Dependências Python
│   ├── main.py                     # Ponto de entrada do servidor FastAPI/Uvicorn
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py               # Caminhos dos artefatos (env/pathlib), constantes e limiares
│   │   ├── fruits.py               # Registro extensível de frutas ("maca" -> modelo)
│   │   ├── schemas.py              # Modelos Pydantic (contratos de entrada e saída)
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   └── classifier.py       # Carregamento do modelo, pré-processamento e inferência
│   │   └── routes/
│   │       ├── __init__.py
│   │       └── predict.py          # Rotas REST (/api/health, /api/fruits, /api/predict)
│   └── tests/
│       ├── __init__.py
│       ├── test_classifier.py      # Testes de pré-processamento, rótulos e inferência
│       └── test_api.py             # Testes dos endpoints HTTP
│
└── frontend/                       # Front-end Web (Bootstrap 5 + TypeScript + Vite)
    ├── Dockerfile                  # Build multi-stage (node:20-alpine -> nginx:alpine)
    ├── nginx.conf                  # Servir página única + proxy reverso /api -> backend:8000
    ├── package.json                # Dependências e scripts de build/dev
    ├── tsconfig.json               # Configuração TypeScript em modo strict
    ├── vite.config.ts              # Configuração Vite e proxy para /api
    ├── index.html                  # Página única (estrutura HTML + Bootstrap, sem CSS inline)
    ├── styles/                     # Arquivos de estilo separados da página e do TypeScript
    │   ├── theme.css               # Variáveis da paleta suave de verdureira e tipografia
    │   ├── layout.css              # Top Bar, câmera quadrada central e painel lateral direito
    │   └── meter.css               # Medidor visual de qualidade (Fruta Boa / Fruta Ruim)
    └── src/                        # Lógica TypeScript modularizada
        ├── main.ts                 # Inicialização da página e orquestração dos eventos
        ├── types/
        │   └── prediction.ts       # Interfaces TypeScript alinhadas ao contrato da API
        ├── services/
        │   ├── api.ts              # Comunicação HTTP relativa (/api/...) com o back-end Python
        │   └── camera.ts           # Permissão do navegador (getUserMedia) e captura 1:1
        └── components/
            ├── fruitSelector.ts    # Botão lateral com ícone de maçã (extensível a novas frutas)
            └── qualityMeter.ts     # Renderização e atualização do medidor abaixo da câmera
```

---

## 8. Padrões de Qualidade e Critérios de Aceitação

### 8.1. Padrões de Código
- **Python (`backend/`):** seguir PEP 8, usar *type hints* em todas as funções públicas, separar responsabilidades por camada e cobrir pré-processamento, leitura de rótulos e endpoints com testes em `pytest`.
- **Web (`frontend/`):** TypeScript em modo `strict` sem uso de `any` desnecessário, Bootstrap 5 para estrutura responsiva, estilos isolados exclusivamente em `frontend/styles/*.css`, código modular e sem CSS/JS inline em `index.html`.
- **Docker:** imagens enxutas com versões fixas (`python:3.11-slim`, `node:20-alpine`, `nginx:alpine`), volumes somente leitura (`:ro`) para o modelo/rótulos e zero dependência de ferramentas instaladas manualmente no host.

### 8.2. Checklist de Aceitação
- [ ] A aplicação possui **somente uma tela** e **nenhuma tela de login**.
- [ ] Existe **somente uma Top Bar** com tema de verdureira e o nome **`If fruta boa`** em verde suave.
- [ ] O tema da página é simplista, com tema de verdureira e **sem cores fortes**.
- [ ] A câmera ocupa um quadrado central (`1:1`) e solicita explicitamente permissão de uso no navegador, tratando recusa e erros.
- [ ] À direita do quadrado da câmera existe um botão com ícone de maçã para selecionar a fruta.
- [ ] O sistema **somente valida a maçã quando o botão da maçã está selecionado** e mantém arquitetura pronta para novas frutas no futuro.
- [ ] Abaixo da câmera existe um medidor claro para **Fruta Boa** ou **Fruta Ruim** (além do estado de aguardando/incerto).
- [ ] A avaliação utiliza Python consumindo `maca.h5`, `tomate.h5` e `labels.txt` da raiz sem modificá-los, com pré-processamento `RGB`, *center crop* `224x224` e normalização `[-1.0, 1.0]`.
- [ ] Os arquivos seguem rigorosamente a separação entre `backend/` (Python), `frontend/index.html` (página), `frontend/styles/` (estilos) e `frontend/src/` (TypeScript).
- [ ] Toda a aplicação e suas ferramentas sobem com um único comando `docker compose up --build`, sem necessidade de instalar Python, TensorFlow ou Node.js na máquina local.
- [ ] Os arquivos `maca.h5`, `tomate.h5` e `labels.txt` são montados como `:ro` no contêiner `backend`, e a página é servida em `http://localhost:8080` com proxy funcional de `/api` para `backend:8000`.
- [ ] Testes automatizados do back-end (`pytest`, executável via `docker compose run --rm backend pytest`) e checagem/build do front-end (`tsc --noEmit` e `npm run build` no estágio builder do Docker) passam sem erros.
