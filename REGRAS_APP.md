# Regras de Desenvolvimento — Aplicativo Classificador de Qualidade de Maçãs

> **Papel:** Coordenação Técnica  
> **Objetivo:** Estabelecer as regras funcionais, técnicas, visuais e arquiteturais para a criação de um aplicativo em Python que solicita acesso à câmera, captura vídeo em tempo real e consulta o modelo já treinado neste repositório para avaliar a qualidade de maçãs (**Boa** ou **Ruim**).

---

## 1. Artefatos Existentes (Somente Leitura)

O aplicativo deve consumir diretamente os arquivos já presentes na raiz do projeto sem modificá-los:

| Arquivo | Função | Restrição |
| :--- | :--- | :--- |
| `keras_model.h5` | Modelo Keras/Teachable Machine já treinado (entrada `[None, 224, 224, 3]`, `float32`, com camadas `DepthwiseConv2D`). | **Não modificar nem retreinar.** |
| `labels.txt` | Rótulos das classes (`0 Boa`, `1 Ruim`). | **Leitura dinâmica obrigatória** (não fixar rótulos manualmente no código). |

- Todos os caminhos devem ser resolvidos com `pathlib.Path` em relação à raiz do projeto para funcionar independentemente do diretório de execução.

---

## 2. Fluxo Obrigatório de Execução

1. **Inicialização do aplicativo:** carregar a interface inicial.
2. **Solicitação de acesso à câmera (obrigatório):**
   - Antes de capturar qualquer imagem, o aplicativo deve solicitar explicitamente permissão do usuário para acessar a câmera.
   - A solicitação deve apresentar opções claras para **Permitir** (ex.: clique no botão `"Permitir câmera"` ou tecla `Enter`/`S`) ou **Recusar** (ex.: clique em `"Recusar"` ou tecla `ESC`/`N`).
   - Se o usuário recusar, o aplicativo deve encerrar sem abrir o dispositivo de vídeo.
3. **Abertura da câmera e carregamento do modelo:**
   - Após o consentimento do usuário, carregar `keras_model.h5` e `labels.txt` uma única vez e iniciar a captura de vídeo (câmera padrão índice `0`, configurável via `--camera`).
4. **Validação em tempo real:**
   - Analisar continuamente os frames da câmera e atualizar em tempo real o painel de qualidade na lateral inferior quando uma maçã for mostrada.
5. **Encerramento seguro:**
   - Permitir encerrar com `Q`, `ESC` ou fechando a janela, sempre liberando a câmera (`cap.release()`) e destruindo janelas dentro de `try ... finally`.

---

## 3. Regras da Interface Visual (Painel na Lateral Inferior)

1. **Posicionamento obrigatório:** o painel de qualidade deve ficar fixo na **lateral inferior** da janela (canto inferior direito, com margem interna confortável e sem obstruir o centro da imagem).
2. **Conteúdo obrigatório do painel:**
   - Cabeçalho identificando a análise (`Qualidade da Maçã`).
   - Classificação principal em destaque: **`Maçã Boa`** ou **`Maçã Ruim`** (ou **`Aguardando maçã / Incerto`** se abaixo do limiar de confiança configurável).
   - **Porcentagem de qualidade** em destaque (ex.: `94.2%`).
   - Indicador comparativo com porcentagem e barra de progresso para ambas as classes (`Boa` e `Ruim`).
3. **Código de cores e legibilidade:**
   - Fundo escuro semitransparente para alto contraste sobre qualquer cena.
   - Destaque **verde** para `Boa`, **vermelho** para `Ruim` e **amarelo/cinza** para leitura incerta.
   - Renderização correta de caracteres acentuados em português (`Maçã`, `Qualidade`, `Câmera`) usando `Pillow` (`PIL.ImageDraw` + fonte TrueType).
4. **Guia visual de enquadramento:**
   - Exibir uma moldura discreta central indicando a área quadrada analisada pelo modelo.
   - Exibir instrução discreta de saída (`Q ou ESC para sair`).

---

## 4. Regras de Pré-processamento e Compatibilidade do Modelo

Para manter total fidelidade ao pipeline com o qual `keras_model.h5` foi treinado:

1. Converter o frame capturado de `BGR` (OpenCV) para `RGB`.
2. Extrair o recorte quadrado central (*center crop*) e redimensionar para `224x224` sem distorcer a proporção da maçã.
3. Converter para `np.float32` e normalizar para o intervalo `[-1.0, 1.0]`:
   ```python
   normalized = (image_array / 127.5) - 1.0
   ```
4. Adicionar a dimensão de lote para formar o tensor `(1, 224, 224, 3)`.
5. **Compatibilidade Keras/TensorFlow:**
   - Carregar `keras_model.h5` com `compile=False`.
   - Tratar a incompatibilidade conhecida de modelos Teachable Machine no Keras 3 (`DepthwiseConv2D` com argumento legado `groups=1`), fornecendo classe compatível via `custom_objects` (ou usando `tf_keras` quando disponível).
6. **Estabilidade da predição:**
   - Aplicar suavização por média móvel dos últimos `N` frames (padrão `N = 6`) para evitar tremulação nos valores percentuais.
   - Utilizar chamada direta do modelo (`model(tensor, training=False)`) no loop de vídeo para melhor desempenho e menor consumo de memória.

---

## 5. Arquitetura e Padrões de Código

Estrutura recomendada do projeto:

```text
AtividadeTreinamentoIA/
├── keras_model.h5          # Modelo treinado (existente)
├── labels.txt              # Rótulos das classes (existente)
├── REGRAS_APP.md           # Regras definidas pela coordenação
├── requirements.txt        # Dependências Python
├── main.py                 # Ponto de entrada executável
└── src/
    ├── __init__.py
    ├── config.py           # Constantes, caminhos e parâmetros configuráveis
    ├── classifier.py       # Carregamento do modelo/labels, pré-processamento e inferência
    ├── ui.py               # Tela de permissão de câmera e painel lateral inferior
    └── app.py              # Orquestração da permissão, câmera e loop principal
```

### Padrões de Qualidade
- Código modular seguindo **PEP 8** e com *type hints*.
- Separação estrita entre inferência de IA (`classifier.py`), desenho de interface (`ui.py`) e controle de câmera/fluxo (`app.py`).
- Mensagens de erro claras caso a câmera não esteja acessível ou algum arquivo obrigatório esteja ausente.
- Dependências isoladas em ambiente virtual (`.venv`) e registradas em `requirements.txt`.

---

## 6. Critérios de Aceitação

- [ ] Solicita acesso à câmera antes de abrir o dispositivo de vídeo.
- [ ] Carrega `keras_model.h5` e `labels.txt` sem erros de compatibilidade.
- [ ] Aplica pré-processamento `RGB`, *center crop* `224x224` e normalização `[-1, 1]`.
- [ ] Exibe o vídeo em tempo real e atualiza continuamente a avaliação ao mostrar uma maçã.
- [ ] Mostra na **lateral inferior** a classificação (`Boa` / `Ruim`) e a **porcentagem de qualidade**.
- [ ] Suaviza oscilações com média móvel e encerra liberando corretamente a câmera (`Q` ou `ESC`).
