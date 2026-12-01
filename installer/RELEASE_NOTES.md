Upscaler de **anime e filmes** com modelos gratuitos (Real-ESRGAN), otimizado para **NVIDIA RTX 4060** + **Ryzen 5 5500** no **Windows 11 26H2**.

## Download

| Arquivo | Para quem |
|---|---|
| **UniversalUpscaler-Setup-*.exe** | **Recomendado.** Instala sem pedir administrador, cria atalhos e baixa os componentes. |
| UniversalUpscaler-*-win-x64.zip | Portátil: extraia e rode `install.bat`, depois `UniversalUpscaler.bat`. |

O instalador é pequeno; durante a instalação ele baixa **PyTorch CUDA, TensorRT, FFmpeg e os modelos** (vários GB, 10 a 30 minutos), que não cabem num arquivo de release.

## Requisitos
- Windows 11 26H2 · NVIDIA GeForce RTX 4060 · driver NVIDIA 580 ou mais novo
- ~8 GB livres em disco · internet durante a instalação

## Destaques
- Interface nativa **WinUI 3** (Mica, Fluent) com arrastar-e-soltar, prévia e progresso com fps/ETA
- **TensorRT FP16** + NVDEC/NVENC (HEVC/AV1 10-bit), conversão de cor na GPU (ideal para o PCIe 3.0 do Ryzen 5 5500)
- Áudio, legendas ASS, fontes e capítulos copiados sem reencode (MKV)
- 6 modelos gratuitos verificados por SHA-256 (anime rápido/HQ, filmes com denoise ajustável)

Dica: Painel de Controle NVIDIA → Configurações 3D → *CUDA – Política de fallback de memória do sistema* = **Preferir sem fallback** para o `python.exe` do programa.
