# Universal Upscaler

Upscaler de **anime e filmes** (vídeos e imagens) com modelos **gratuitos**, otimizado
exclusivamente para:

| Componente | Requisito |
|---|---|
| Sistema | **Windows 11 26H2** (ou mais novo) — verificado no início |
| GPU | **NVIDIA GeForce RTX 4060** (Ada Lovelace, sm_89, 8 GB) — verificada no início |
| CPU | Calibrado para **AMD Ryzen 5 5500** (6C/12T, PCIe 3.0); funciona com outras |
| Driver | NVIDIA **580 ou mais novo** (CUDA 13) |

## Instalação

**Jeito mais fácil:** baixe o **`UniversalUpscaler-Setup-*.exe`** na página de
[Releases](https://github.com/Lordsenpaixd/Universal-Upscaler/releases/latest) e execute. Ele instala
sem pedir administrador, cria atalhos e baixa os componentes (PyTorch CUDA, TensorRT, FFmpeg e
modelos — vários GB). O mesmo release tem uma versão portátil em ZIP.

**A partir do código-fonte:**

1. Baixe/clone este repositório.
2. Dê dois cliques em **`install.bat`**. Ele:
   - confere o Windows 11 26H2, a RTX 4060 e o driver;
   - instala o Python 3.12 (via winget, se faltar) e cria `.venv`;
   - instala PyTorch com CUDA 13.2, PySide6 e **TensorRT** (opcional, mais rápido);
   - instala o FFmpeg completo (`winget install Gyan.FFmpeg`) para NVDEC/NVENC;
   - baixa os modelos (~230 MB) e roda um diagnóstico.

Opções: `install.ps1 -NoTensorRT` (só PyTorch) e `-SkipModels`.

## Uso

**Interface gráfica:** `UniversalUpscaler.bat` — arraste vídeos, imagens ou pastas, escolha
modelo e resolução e clique em *Iniciar*. Use **Prévia** para testar 10 s antes do episódio inteiro.

A interface principal é **nativa em WinUI 3** (Mica, controles Fluent do Windows 11), compilada
pelo instalador em `app\UniversalUpscaler.exe` (ou manualmente com `build-winui.bat`, que exige o
.NET 10 SDK). Se ela não estiver compilada, o atalho abre a interface alternativa em PySide6.
A WinUI conversa com o motor Python pelo protocolo `python -m universal_upscaler --json`
(eventos JSON por linha; veja `universal_upscaler/protocol.py`).

**Linha de comando:**

```bat
uupscale.bat episodio.mkv --model anime-video --res 2160p
uupscale.bat filme.mp4 --model film-fast --denoise 0.3 --res 1080p --encoder av1
uupscale.bat C:\fotos -o C:\saida --model anime-hq
uupscale.bat episodio.mkv --start 120 --duration 10
uupscale.bat --check
uupscale.bat --list-models
```

## Modelos (todos gratuitos, BSD-3, Real-ESRGAN)

Baixados dos releases oficiais do GitHub e verificados por **SHA-256**.

| id | Uso | Escala | Velocidade |
|---|---|---|---|
| `anime-video` | Episódios de anime (**padrão**) | 4x | muito rápido |
| `anime-hq` | Anime com traços mais nítidos | 4x | médio |
| `film-fast` | Filmes/live-action, **denoise ajustável** (`--denoise 0..1`) | 4x | muito rápido |
| `film-hq` | Filmes, máximo detalhe | 4x | lento |
| `film-natural` | Filmes sem "texturas inventadas" (RealESRNet) | 4x | lento |
| `film-2x` | Filmes, fator nativo 2x | 2x | médio |

Também aceita qualquer `.pth`/`.safetensors` suportado pelo [spandrel](https://github.com/chaiNNer-org/spandrel)
(ex.: modelos do OpenModelDB) via `--model caminho\modelo.pth` ou *Personalizado* na GUI.

## Otimizações

### GPU — RTX 4060
- **FP16 nos Tensor Cores** + memória `channels_last`.
- **TensorRT** (quando instalado): engine FP16 "strongly typed" de **forma dinâmica** — construída
  **uma única vez por modelo** (5-15 min nos modelos de alta qualidade, 1-3 min nos compactos) e
  reaproveitada para qualquer resolução, em cache em `%LOCALAPPDATA%\UniversalUpscaler\tensorrt`.
  O andamento aparece no log e dá para cancelar. `--trt-static` gera uma engine por resolução
  (ligeiramente mais rápida, mas reconstrói a cada tamanho novo). Compatível com TensorRT 10 e 11.
- **Formas sempre fixas** (quadro inteiro ou blocos de tamanho constante) → autotuning do
  cuDNN/TensorRT feito uma vez só.
- **Gestão de 8 GB de VRAM**: perfis por arquitetura (Compact roda o quadro 1080p inteiro; RRDB usa
  blocos 512 com lote 2). Se faltar memória, o plano é reduzido automaticamente e memorizado.
- **NVDEC** para decodificar, **NVENC** (HEVC/AV1 10-bit ou H.264) para codificar.
- **Conversão de cor YUV↔RGB na própria GPU** (BT.601/709/2020, siting MPEG-2) — sem swscale.

### CPU — Ryzen 5 5500
- O 5500 tem **PCIe 3.0**, e a RTX 4060 usa 8 pistas (~7,9 GB/s). Por isso os quadros trafegam em
  **NV12/P010** (metade do tamanho de RGB), e as cópias host↔GPU rodam num **stream CUDA
  separado**, sobrepostas ao cálculo do quadro seguinte.
- Divisão de threads para 12 threads lógicos: PyTorch 4 · decodificador por software 6 ·
  compressão de imagens 5 workers.
- Processo e FFmpeg com prioridade **acima do normal** (configurável) e **EcoQoS/Power
  Throttling desativado** — o Windows 11 não reduz o desempenho quando a janela é minimizada.
- Pastas de imagens rodam em pipeline: a CPU decodifica as próximas e comprime (PNG/WebP/JPG) as
  prontas enquanto a GPU faz o upscale.
- A rede neural **não** é dividida com a CPU: no 5500 ela seria ~100x mais lenta que na 4060 e só
  atrasaria a GPU. A CPU fica com E/S, demux/mux e compressão.

### RAM
- Fila de quadros pré-carregados em **memória pinned** (DMA direto para a GPU), dimensionada
  automaticamente: até 12% da RAM livre (teto de 3 GB). Ex.: 1080p→4K ≈ 28 MB/quadro.
  Ajuste com `--queue-frames N`.

### Recomendações no Windows
- Painel de Controle NVIDIA → Configurações 3D → **CUDA – Política de fallback de memória do
  sistema = Preferir sem fallback** (para `python.exe`/`pythonw.exe`). Sem isso, ao estourar os
  8 GB o driver usa a RAM pela PCIe 3.0 e tudo fica muito lento, em vez de o programa reduzir os blocos.
- Configurações → Sistema → Tela → Elementos gráficos → **Agendamento de GPU acelerado por hardware: ativado**.
- Plano de energia **Alto desempenho** ou **Desempenho máximo** durante longas conversões.

## Qualidade de vídeo

- Saída padrão **HEVC 10-bit** (reduz banding em degradês de anime), `CQ 19`, preset `p5`,
  AQ espacial/temporal, lookahead 32, B-frames como referência.
- Fontes 10-bit (anime "Hi10P", HDR) são lidas como P010 de ponta a ponta. HDR mantém as tags
  PQ/HLG/BT.2020.
- Áudio, legendas (inclusive ASS), fontes anexadas, capítulos e metadados são copiados sem
  reencode (use **MKV**; MP4 leva só áudio).
- Sem tag de cor, HD é tratado como BT.709 e SD como BT.601. Vídeos entrelaçados: `--deinterlace`.

## Desenvolvimento

```bat
.venv\Scripts\python -m pip install -e .[dev]
.venv\Scripts\python -m pytest
```

Os testes rodam na CPU (inclusive o pipeline de vídeo completo, trocando o NVENC por
libx264/libx265). `UU_TEST_MODELS=<pasta com .pth>` habilita os testes com os modelos reais.
`UU_ALLOW_UNSUPPORTED=1` transforma os bloqueios de SO/GPU em avisos — **não suportado**, só para
desenvolvimento.

## Licenças

Código: MIT. Modelos Real-ESRGAN: BSD-3-Clause (© Xintao Wang). FFmpeg, PyTorch, TensorRT e
PySide6 seguem suas próprias licenças.
