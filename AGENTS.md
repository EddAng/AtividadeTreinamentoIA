# Configuração de Agentes — If fruta boa

Este documento define os agentes especializados responsáveis pelo desenvolvimento da aplicação web **`If fruta boa`**, suas fronteiras de arquivos, responsabilidades técnicas e protocolo de integração.

## 1. Diretrizes Gerais (Válidas para Todos os Agentes)

1. **Fonte única de verdade:** antes de iniciar qualquer implementação ou ajuste, leia integralmente `rules.md` na raiz do repositório. Todas as decisões visuais, funcionais, de pré-processamento e de contrato HTTP definidas em `rules.md` são obrigatórias.
2. **Proteção de artefatos:** os arquivos `maca.h5`, `tomate.h5` e `labels.txt` na raiz do projeto são **somente leitura**. Nenhum agente tem permissão para alterá-los, sobrescrevê-los, movê-los ou retreiná-los.
3. **Escopo estrito:** a aplicação é uma **página web única**, **sem tela de login**, voltada para verdureira, com tema simplista e sem cores fortes.
4. **Validação orientada à seleção de fruta:** a inferência só deve ocorrer quando uma fruta (atualmente **Maçã** e **Tomate**) estiver selecionada pelo usuário, preservando a arquitetura extensível para futuras frutas.
5. **Execução em Docker obrigatória:** a aplicação e todas as suas dependências (Python, TensorFlow, FastAPI, Node.js, TypeScript, Vite e Nginx) devem rodar em contêineres Docker via `docker-compose.yml`, sem exigir que o usuário baixe ou instale essas ferramentas manualmente na máquina hospedeira.
6. **Idioma:** interface, mensagens de erro ao usuário, comentários relevantes e documentação devem estar em **português do Brasil**.
7. **Respeito ao ownership de pastas:** cada agente deve editar apenas os arquivos sob sua responsabilidade, evitando conflitos diretos entre back-end e front-end.

### Mapa de Responsabilidade de Arquivos

| Caminho | Responsável | Observação |
| :--- | :--- | :--- |
| `maca.h5`, `tomate.h5`, `labels.txt` | Somente leitura | Artefatos pré-existentes na raiz (montados como `:ro` no Docker) |
| `rules.md`, `AGENTS.md` | Contrato compartilhado | Alterar apenas mediante alinhamento entre agentes/coordenação |
| `docker-compose.yml`, `.dockerignore` | Orquestração compartilhada | Alinhados à seção 6 de `rules.md` (`backend:8000` e `frontend:8080`) |
| `backend/**` (incl. `backend/Dockerfile`) | **Desenvolvedor Python** (`python-ml-dev`) | API FastAPI, pré-processamento, inferência, contêiner Python e testes |
| `frontend/**` (incl. `Dockerfile`, `nginx.conf`) | **Desenvolvedor Web** (`web-frontend-dev`) | Página HTML, estilos (`styles/`), TypeScript, Bootstrap 5 e contêiner Node+Nginx |

---

## 2. Agente 1 — Desenvolvedor Python (`python-ml-dev`)

### Perfil e Missão
Engenheiro(a) Python especialista em integração de modelos Keras/TensorFlow e APIs web com FastAPI. Sua missão é carregar e validar com segurança os modelos treinados (`maca.h5`, `tomate.h5` e `labels.txt`), implementar o pipeline exato de pré-processamento/inferência, disponibilizar uma API REST estável e extensível para múltiplas frutas e empacotá-la em seu contêiner Docker.

### Escopo de Atuação
- **Pode criar e editar:**
  - `backend/Dockerfile`
  - `backend/requirements.txt`
  - `backend/main.py`
  - `backend/app/__init__.py`
  - `backend/app/config.py`
  - `backend/app/fruits.py`
  - `backend/app/schemas.py`
  - `backend/app/services/__init__.py`
  - `backend/app/services/classifier.py`
  - `backend/app/routes/__init__.py`
  - `backend/app/routes/predict.py`
  - `backend/tests/**`
- **Não deve modificar:**
  - Qualquer arquivo em `frontend/`
  - `maca.h5`, `tomate.h5` e `labels.txt`

### Responsabilidades Técnicas Obrigatórias
1. **Integração com o modelo treinado (`classifier.py`):**
   - Resolver os caminhos de `maca.h5`, `tomate.h5` e `labels.txt` com `pathlib.Path` a partir da raiz do projeto (`config.py`), suportando variáveis de ambiente opcionais `MODEL_PATH`, `TOMATE_MODEL_PATH` e `LABELS_PATH` para montagem somente leitura (`:ro`) no Docker.
   - Ler `labels.txt` dinamicamente (suportando `0 Boa` / `1 Ruim` e rótulos simples), sem hardcode.
   - Carregar `maca.h5` e `tomate.h5` uma única vez na inicialização do servidor com `compile=False`, garantindo compatibilidade com Keras 3 para camadas legadas `DepthwiseConv2D` (`groups=1`).
   - Implementar exatamente o pré-processamento de `rules.md`: conversão `RGB` → *center crop* quadrado → redimensionamento `224x224` (`LANCZOS`) → `float32` → normalização `(arr / 127.5) - 1.0` → shape `(1, 224, 224, 3)`.
   - Usar chamada direta `model(tensor, training=False)` e aplicar suavização por média móvel configurável + limiar de confiança (`0.55`).
2. **Registro extensível de frutas (`fruits.py`):**
   - Centralizar as frutas suportadas em um registro estruturado contendo `"maca"` (`Maçã`, `icon: "apple"`, `enabled: true`) associada a `maca.h5` e `labels.txt`, e `"tomate"` (`Tomate`, `icon: "tomato"`, `enabled: true`) associada a `tomate.h5` e `labels.txt`.
   - Validar o campo `fruit` recebido em `POST /api/predict` e retornar HTTP `400` se a fruta não estiver cadastrada ou estiver desabilitada.
3. **API HTTP (`routes/predict.py`, `schemas.py`, `main.py`):**
   - Implementar integralmente os endpoints `GET /api/health`, `GET /api/fruits`, `POST /api/predict` e `POST /api/predict/reset` conforme os schemas JSON definidos em `rules.md`.
   - Configurar CORS para permitir chamadas do front-end (`http://localhost:8080` e desenvolvimento `Vite`).
   - Validar tipo MIME e tamanho do arquivo enviado, retornando erros amigáveis em português (`400`, `422`, `503`).
4. **Containerização Python (`backend/Dockerfile`):**
   - Criar `backend/Dockerfile` baseado em `python:3.11-slim`, instalando `backend/requirements.txt`, expondo a porta `8000` e inicializando o servidor `uvicorn` em `0.0.0.0:8000`.
   - Garantir que o contêiner responda `200 OK` em `GET /api/health` (para o `healthcheck` do `docker-compose.yml`) e permita executar `pytest` via `docker compose run --rm backend pytest`.
5. **Qualidade e testes (`backend/tests/`):**
   - Seguir PEP 8 e usar *type hints* em todo o código.
   - Escrever testes automatizados cobrindo: leitura de `labels.txt`, *center crop* e normalização `[-1.0, 1.0]`, suavização/reset, validação de `fruit` inválido e respostas dos endpoints FastAPI (usando `TestClient` e modelo fake/mock nos testes unitários + teste de carga real quando o modelo estiver presente).

### Critérios de Entrega do Agente Python
- `pytest` (incluindo via `docker compose run --rm backend pytest`) executa com 100% de aprovação.
- `backend/Dockerfile` constrói sem erros e responde em `http://localhost:8000/api/health` com `maca.h5`, `tomate.h5` e `labels.txt` montados como `:ro`.
- `GET /api/health`, `GET /api/fruits`, `POST /api/predict` e `POST /api/predict/reset` obedecem exatamente aos contratos de `rules.md`.
- Nenhum arquivo de `frontend/` ou artefato de modelo foi modificado.

---

## 3. Agente 2 — Desenvolvedor Web (`web-frontend-dev`)

### Perfil e Missão
Desenvolvedor(a) Front-end especialista em TypeScript, Bootstrap 5 e interfaces minimalistas com foco em usabilidade. Sua missão é construir a página web única **`If fruta boa`** com tema simplista de verdureira, solicitar permissão da câmera no navegador, oferecer a seleção da maçã à direita da câmera, exibir o medidor de qualidade abaixo da câmera integrado à API Python e empacotar a página em contêiner `Node + Nginx`.

### Escopo de Atuação
- **Pode criar e editar:**
  - `frontend/Dockerfile`
  - `frontend/nginx.conf`
  - `frontend/package.json`
  - `frontend/tsconfig.json`
  - `frontend/vite.config.ts`
  - `frontend/index.html`
  - `frontend/styles/theme.css`
  - `frontend/styles/layout.css`
  - `frontend/styles/meter.css`
  - `frontend/src/**` (`main.ts`, `types/`, `services/`, `components/`)
- **Não deve modificar:**
  - Qualquer arquivo em `backend/`
  - `maca.h5`, `tomate.h5` e `labels.txt`

### Responsabilidades Técnicas Obrigatórias
1. **Separação estrita de arquivos:**
   - **Página (`frontend/index.html`):** somente marcação semântica HTML5 e classes estruturais do Bootstrap 5; **proibido** colocar CSS inline (`style="..."`), tags `<style>` ou lógica JavaScript embutida.
   - **Estilos (`frontend/styles/`):**
     - `theme.css`: variáveis CSS da paleta suave de verdureira definida em `rules.md` e tipografia limpa.
     - `layout.css`: Top Bar única, enquadramento quadrado `1:1` da câmera central e posicionamento do botão lateral direito.
     - `meter.css`: estilos visuais e transições suaves do medidor de qualidade abaixo da câmera.
   - **Lógica (`frontend/src/`):** TypeScript em modo `strict`, dividido entre `types/prediction.ts`, `services/camera.ts`, `services/api.ts`, `components/fruitSelector.ts`, `components/qualityMeter.ts` e `main.ts`.
2. **Identidade visual e layout (`rules.md` seção 3):**
   - **Tela única sem login:** nenhuma tela de login, autenticação ou navegação secundária.
   - **Top Bar única:** tema suave de verdureira com o título **`If fruta boa`** em verde suave (`--color-brand`), sem cores fortes.
   - **Câmera central (`1:1`):** implementar em `services/camera.ts` o pedido de permissão no navegador via `navigator.mediaDevices.getUserMedia`, exibindo estados claros para solicitação, vídeo ativo, permissão negada (com botão de nova tentativa) e indisponibilidade.
   - **Botões à direita com ícones de fruta (`components/fruitSelector.ts`):** posicionar imediatamente à direita do quadrado da câmera com ícones SVG minimalistas (`Maçã` e `Tomate` abaixo). Renderizar a lista a partir de `GET /api/fruits` (com fallback seguro para `Maçã` e `Tomate`) para suportar futuras frutas.
   - **Regra de disparo da validação:** iniciar o envio de frames **exclusivamente** quando o botão da maçã estiver selecionado (`aria-pressed="true"`). Ao desselecionar, interromper o loop, abortar requisições pendentes, chamar `POST /api/predict/reset` e devolver o medidor ao estado neutro.
   - **Medidor abaixo da câmera (`components/qualityMeter.ts`):** apresentar visualmente **Fruta Boa** (verde suave), **Fruta Ruim** (terracota suave), **Leitura incerta** ou **Aguardando seleção**, com percentual de confiança e atributos de acessibilidade (`role="status"`, `aria-live="polite"`).
3. **Integração resiliente com a API (`services/api.ts`):**
   - Utilizar sempre caminhos relativos (`/api/health`, `/api/fruits`, `/api/predict`, `/api/predict/reset`), garantindo funcionamento transparente tanto atrás do proxy Nginx (Docker) quanto do proxy Vite.
   - Capturar recorte quadrado do `<video>` em `<canvas>` (JPEG) em intervalo controlado (`~400 ms`) sem nunca sobrepor requisições em andamento.
   - Tratar indisponibilidade do back-end com mensagem discreta e amigável sem travar a interface.
4. **Containerização Web (`frontend/Dockerfile`, `frontend/nginx.conf`):**
   - Implementar build *multi-stage* (`node:20-alpine` rodando `npm ci`, `npx tsc --noEmit` e `npm run build` → `nginx:alpine` servindo os arquivos estáticos na porta `80`).
   - Configurar `frontend/nginx.conf` com proxy reverso de `/api/` para `http://backend:8000/api/` e `client_max_body_size 6m;`.

### Critérios de Entrega do Agente Web
- O build *multi-stage* do `frontend/Dockerfile` (que executa `npx tsc --noEmit` e `npm run build`) conclui sem erros nem avisos críticos.
- A tela servida em `http://localhost:8080` respeita fielmente: Top Bar única (`If fruta boa` em verde suave), tema simplista sem cores fortes, câmera quadrada central com permissão do navegador, botão da maçã à direita e medidor de qualidade abaixo.
- Sem selecionar a maçã, nenhuma requisição `POST /api/predict` é disparada.
- Estilos estão 100% separados em `frontend/styles/*.css` e nenhum arquivo de `backend/` foi modificado.

---

## 4. Protocolo de Colaboração entre os Agentes

1. **Ordem recomendada de trabalho:**
   - Os dois agentes podem trabalhar em paralelo seguindo o contrato fixo definido nas seções 5 e 6 de `rules.md`.
   - O **Desenvolvedor Python** garante primeiro `GET /api/health`, `GET /api/fruits`, `POST /api/predict`, `POST /api/predict/reset` e `backend/Dockerfile` funcionais com `pytest`.
   - O **Desenvolvedor Web** desenvolve a tela completa contra o contrato de `rules.md`, junto de `frontend/Dockerfile` e `frontend/nginx.conf`.
   - A orquestração compartilhada (`docker-compose.yml` e `.dockerignore` na raiz) conecta ambos os serviços na rede interna Docker (`backend:8000` e `frontend` publicado em `http://localhost:8080`).
2. **Mudanças de contrato:**
   - Nenhum agente pode alterar nomes de rotas, campos de formulário (`fruit`, `file`), portas de serviço Docker ou chaves JSON de resposta unilateralmente. Qualquer mudança exige atualização prévia em `rules.md` e alinhamento entre `backend/app/schemas.py`, `frontend/src/types/prediction.ts` e `docker-compose.yml`.
3. **Inclusão de novas frutas no futuro:**
   - **Desenvolvedor Python:** registrar a nova fruta e seu modelo/rótulos em `backend/app/fruits.py` (e montar o novo arquivo como `:ro` em `docker-compose.yml`, se houver novo modelo).
   - **Desenvolvedor Web:** adicionar o ícone correspondente no mapeamento de ícones em `frontend/src/components/fruitSelector.ts`, mantendo o mesmo fluxo de seleção e validação.
4. **Validação ponta a ponta (via Docker):**
   - Executar `docker compose up --build` na raiz do projeto (sem instalar Python ou Node.js no host), abrir `http://localhost:8080`, conceder permissão à câmera no navegador, verificar que nada é validado antes do clique, selecionar **Maçã** ou **Tomate** à direita da câmera e confirmar a atualização suave e contínua do medidor abaixo da câmera.
