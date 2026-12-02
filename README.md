# If fruta boa

Aplicação web simples e prática para **validação visual da qualidade de frutas** em verdureiras, utilizando a câmera do navegador e um modelo treinado de inteligência artificial.

---

## O que é a aplicação

- **Tela única sem login:** interface direta, com tema leve de verdureira e sem cores fortes, pensada para uso rápido no dia a dia.
- **Validação sob seleção:** a câmera aparece em destaque no centro da tela e a análise só começa quando o usuário clica no botão da fruta à direita (atualmente **Maçã** e **Tomate**).
- **Medidor em tempo real:** logo abaixo da câmera, o medidor indica se a fruta está **Fruta Boa**, **Fruta Ruim** ou se a leitura ainda está incerta, com suavização contínua dos resultados.

---

## Estrutura de pastas e arquivos

```text
AtividadeTreinamentoIA/
├── maca.h5                 # Modelo treinado da maçã (somente leitura)
├── tomate.h5               # Modelo treinado do tomate (somente leitura)
├── labels.txt              # Rótulos das classes dos modelos (somente leitura)
├── docker-compose.yml      # Orquestração dos contêineres backend e frontend
├── .dockerignore           # Arquivos ignorados no build Docker
├── README.md               # Documentação do projeto
├── rules.md                # Regras visuais, técnicas e contratos da API
├── AGENTS.md               # Definição de responsabilidades dos agentes
│
├── backend/                # API Python (FastAPI + TensorFlow/Keras)
│   ├── Dockerfile          # Imagem Python 3.11-slim com Uvicorn
│   ├── requirements.txt    # Dependências Python
│   ├── main.py             # Inicialização do servidor FastAPI
│   ├── app/                # Configurações, registro de frutas, schemas, rotas e inferência
│   └── tests/              # Testes automatizados com pytest
│
└── frontend/               # Interface web (Bootstrap 5 + TypeScript + Vite + Nginx)
    ├── Dockerfile          # Build multi-stage (Node 20 -> Nginx Alpine)
    ├── nginx.conf          # Servidor estático e proxy reverso /api -> backend:8000
    ├── package.json        # Dependências e scripts TypeScript/Vite
    ├── tsconfig.json       # Configuração TypeScript (modo strict)
    ├── vite.config.ts      # Configuração do Vite
    ├── index.html          # Página única HTML5 sem CSS/JS inline
    ├── styles/             # Arquivos CSS separados (theme.css, layout.css, meter.css)
    └── src/                # Código TypeScript modular (câmera, API, seletor e medidor)
```

---

## Pré-requisitos

- **Docker** e **Docker Compose** instalados na máquina.
- **Não é necessário** instalar Python, TensorFlow, Node.js ou Nginx localmente — tudo roda dentro dos contêineres.

---

## Como construir e subir com Docker Compose

Na raiz do projeto (`AtividadeTreinamentoIA/`), execute:

- **Construir as imagens e iniciar os serviços:**
  ```bash
  docker compose up --build
  ```

- **Iniciar novamente usando as imagens já construídas:**
  ```bash
  docker compose up
  ```

- **Parar e remover os contêineres:**
  ```bash
  docker compose down
  ```

> O Docker Compose sobe primeiro o serviço `backend` (porta `8000`, montando `maca.h5`, `tomate.h5` e `labels.txt` em modo somente leitura `:ro`) e aguarda o `healthcheck` ficar saudável antes de liberar o `frontend` (porta `8080`).

---

## Como usar a aplicação

1. Após subir os contêineres, abra o navegador em:
   `http://localhost:8080`
2. Quando solicitado pelo navegador, **permita o acesso à câmera**.
3. Aponte a câmera para a fruta desejada. Antes de selecionar uma fruta, nenhuma análise é enviada ao servidor.
4. Clique no botão **Maçã** ou **Tomate** à direita da câmera para iniciar a validação contínua.
5. Acompanhe o resultado no **Medidor de Qualidade** abaixo da câmera (**Fruta Boa**, **Fruta Ruim** ou leitura incerta com percentual de confiança).
6. Clique novamente no botão da fruta selecionada para pausar a validação e reiniciar o medidor.

---

## Como executar os testes do back-end

Para rodar a suíte de testes automatizados (`pytest`) dentro do contêiner Python, sem precisar configurar ambiente local:

```bash
docker compose run --rm backend pytest
```
