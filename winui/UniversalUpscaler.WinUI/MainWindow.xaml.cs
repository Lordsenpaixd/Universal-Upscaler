using System.Collections.ObjectModel;
using System.Globalization;
using System.Text;
using System.Text.Json;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.Windows.Storage.Pickers;
using Windows.ApplicationModel.DataTransfer;

namespace UniversalUpscaler.WinUI;

public sealed partial class MainWindow : Window
{
    private const string CustomModelTag = "__custom__";

    private static readonly string[] MediaExtensions =
    [
        ".mkv", ".mp4", ".m4v", ".mov", ".avi", ".webm", ".ts", ".m2ts", ".wmv", ".flv", ".mpg", ".mpeg", ".vob",
        ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif",
    ];

    // (rótulo já está no XAML) -> argumentos da CLI
    private static readonly string[][] ResolutionArgs =
    [
        [], ["--scale", "2"], ["--height", "720"], ["--height", "1080"], ["--height", "1440"], ["--height", "2160"],
    ];

    private readonly ObservableCollection<string> _files = [];
    private readonly AppSettings _settings = AppSettings.Load();
    private Backend? _backend = Backend.Locate();
    private Func<Task>? _statusAction;
    private readonly Dictionary<string, (string Description, bool Denoise)> _modelInfo = [];
    private readonly StringBuilder _log = new();
    private bool _platformOk;
    private bool _busy;

    public MainWindow()
    {
        InitializeComponent();
        SystemBackdrop = new MicaBackdrop();
        ExtendsContentIntoTitleBar = true;
        SetTitleBar(AppTitleBar);
        var icon = Path.Combine(AppContext.BaseDirectory, "app.ico");
        if (File.Exists(icon)) AppWindow.SetIcon(icon);
        AppWindow.Resize(new Windows.Graphics.SizeInt32(1320, 960));

        FileList.ItemsSource = _files;
        _files.CollectionChanged += (_, _) => DropHint.Visibility = _files.Count == 0 ? Visibility.Visible : Visibility.Collapsed;

        ApplySettings();
        Closed += (_, _) =>
        {
            SaveSettings();
            _backend?.Kill();
        };
        Root.Loaded += async (_, _) => await InitializeBackendAsync();
    }

    // ------------------------------------------------------------------ inicialização
    private async Task InitializeBackendAsync()
    {
        if (_backend is null)
        {
            if (Backend.FindAppRoot() is not null)
            {
                ShowStatus(InfoBarSeverity.Warning, "Componentes não instalados",
                    "Falta instalar o PyTorch CUDA, TensorRT, FFmpeg e os modelos (vários GB, 10 a 30 minutos).");
                ShowStatusAction("Instalar agora", RunInstallerAsync);
            }
            else
            {
                ShowStatus(InfoBarSeverity.Error, "Motor não encontrado",
                    "Abra o programa pela pasta do Universal Upscaler (onde fica o install.bat).");
            }
            return;
        }
        HideStatusAction();

        await _backend.RunAsync(["--list-models"], e =>
        {
            if (e.Type() != "models") return;
            DispatcherQueue.TryEnqueue(() => FillModels(e.GetProperty("models")));
        }, trackAsCurrent: false);

        await RunCheckAsync();
    }

    private void FillModels(JsonElement list)
    {
        ModelBox.Items.Clear();
        _modelInfo.Clear();
        foreach (var m in list.EnumerateArray())
        {
            var id = m.Str("id");
            _modelInfo[id] = (m.Str("description"), m.Bool("denoise"));
            ModelBox.Items.Add(new ComboBoxItem { Content = m.Str("name"), Tag = id });
        }
        ModelBox.Items.Add(new ComboBoxItem { Content = "Personalizado (.pth / .safetensors)...", Tag = CustomModelTag });

        var wanted = _settings.Model == CustomModelTag && !File.Exists(_settings.CustomModelPath) ? "anime-video" : _settings.Model;
        SelectByTag(ModelBox, wanted);
        if (ModelBox.SelectedIndex < 0) ModelBox.SelectedIndex = 0;
    }

    private async Task RunCheckAsync()
    {
        if (_backend is null) return;
        ShowStatus(InfoBarSeverity.Informational, "Verificando sistema...", "Windows 11 26H2, RTX 4060, FFmpeg e TensorRT");
        StartButton.IsEnabled = false;
        await _backend.RunAsync(["--check"], e =>
        {
            if (e.Type() == "check") DispatcherQueue.TryEnqueue(() => OnCheck(e));
        }, trackAsCurrent: false);
    }

    private void OnCheck(JsonElement e)
    {
        _platformOk = e.Bool("ok");
        if (e.Bool("ffmpeg_missing")) ShowStatusAction("Baixar FFmpeg", DownloadFfmpegAsync);
        else HideStatusAction();

        var parts = new List<string>();
        if (e.Has("windows")) parts.Add(e.Str("windows"));
        if (e.Has("gpu")) parts.Add(e.Str("gpu"));
        parts.Add(e.Bool("tensorrt") ? "TensorRT disponível" : "TensorRT não instalado (PyTorch CUDA)");

        var hw = new List<string> { e.Str("cpu") };
        if (e.Bool("ryzen_5500")) hw.Add("Perfil Ryzen 5 5500: cor YUV na GPU (PCIe 3.0), 6 threads p/ decoder, 5 p/ imagens.");
        if (e.Has("pcie")) hw.Add(e.Str("pcie"));
        HardwareText.Text = string.Join("\n", hw);

        if (_platformOk)
            ShowStatus(InfoBarSeverity.Success, "Pronto", string.Join("  •  ", parts));
        else if (e.Bool("ffmpeg_missing") && e.Has("gpu"))
            ShowStatus(InfoBarSeverity.Warning, "FFmpeg necessário",
                "O FFmpeg lê e grava os vídeos com NVDEC/NVENC. Clique em 'Baixar FFmpeg' (~100 MB, verificado por SHA-256).");
        else
            ShowStatus(InfoBarSeverity.Error, "Plataforma não suportada", e.Str("message"));

        UpdateButtons();
    }

    // ------------------------------------------------------------------ FFmpeg
    private void ShowStatusAction(string text, Func<Task> action)
    {
        StatusActionButton.Content = text;
        StatusActionButton.Visibility = Visibility.Visible;
        _statusAction = action;
    }

    private void HideStatusAction()
    {
        StatusActionButton.Visibility = Visibility.Collapsed;
        _statusAction = null;
    }

    private async void StatusAction_Click(object sender, RoutedEventArgs e)
    {
        if (_statusAction is null || _busy) return;
        StatusActionButton.IsEnabled = false;
        try { await _statusAction(); }
        finally { StatusActionButton.IsEnabled = true; }
    }

    /// <summary>Roda o install.ps1 numa janela de console visível e recarrega o motor ao final.</summary>
    private async Task RunInstallerAsync()
    {
        var root = Backend.FindAppRoot();
        if (root is null) return;
        SetBusy(true);
        CancelButton.IsEnabled = false;
        ShowStatus(InfoBarSeverity.Informational, "Instalando componentes...",
            "Acompanhe na janela do PowerShell. Isso pode levar de 10 a 30 minutos.");
        try
        {
            var psi = new System.Diagnostics.ProcessStartInfo("powershell.exe")
            {
                UseShellExecute = true,
                WorkingDirectory = root,
            };
            foreach (var a in new[] { "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", Path.Combine(root, "install.ps1"), "-FromSetup" })
                psi.ArgumentList.Add(a);
            using var proc = System.Diagnostics.Process.Start(psi);
            if (proc is not null) await proc.WaitForExitAsync();
        }
        catch (Exception ex)
        {
            Program.Report(ex, "Instalador", showDialog: false);
            AppendLog($"Não foi possível iniciar o instalador: {ex.Message}");
        }
        SetBusy(false);
        _backend = Backend.Locate();
        await InitializeBackendAsync();
    }

    private async Task DownloadFfmpegAsync()
    {
        if (_backend is null || _busy) return;
        SetBusy(true);
        CurrentFileText.Text = "Baixando FFmpeg...";
        FileProgress.IsIndeterminate = true;
        var failed = "";
        await _backend.RunAsync(["--install-ffmpeg"], ev => DispatcherQueue.TryEnqueue(() =>
        {
            switch (ev.Type())
            {
                case "download":
                    var total = ev.Num("total");
                    if (total > 0)
                    {
                        FileProgress.IsIndeterminate = false;
                        FileProgress.Value = ev.Num("done") / total;
                        ProgressText.Text = $"{ev.Num("done") / 1048576:F0} / {total / 1048576:F0} MB";
                    }
                    break;
                case "log":
                    AppendLog(ev.Str("msg"));
                    break;
                case "finished":
                    if (!ev.Bool("ok")) failed = ev.Str("message");
                    AppendLog(ev.Str("message"));
                    break;
            }
        }));
        FileProgress.IsIndeterminate = false;
        SetBusy(false);
        CurrentFileText.Text = string.IsNullOrEmpty(failed) ? "FFmpeg instalado." : "Falha ao baixar o FFmpeg.";
        ProgressText.Text = failed;
        await RunCheckAsync();
    }

    // ------------------------------------------------------------------ arquivos
    private void AddPaths(params string[] paths)
    {
        foreach (var p in paths)
        {
            var ok = Directory.Exists(p) || MediaExtensions.Contains(Path.GetExtension(p).ToLowerInvariant());
            if (ok && !_files.Contains(p, StringComparer.OrdinalIgnoreCase))
                _files.Add(p);
        }
        UpdateButtons();
    }

    // Seletores do Windows App SDK (Microsoft.Windows.Storage.Pickers): feitos para WinUI 3 sem
    // pacote. O seletor antigo (Windows.Storage.Pickers) derrubava o app neste cenário.
    private async Task<string[]> PickFilesAsync(IEnumerable<string> extensions)
    {
        try
        {
            var picker = new FileOpenPicker(AppWindow.Id) { SuggestedStartLocation = PickerLocationId.VideosLibrary };
            foreach (var ext in extensions) picker.FileTypeFilter.Add(ext);
            var files = await picker.PickMultipleFilesAsync();
            return files is null ? [] : files.Select(f => f.Path).ToArray();
        }
        catch (Exception ex)
        {
            PickerFailed(ex);
            return [];
        }
    }

    private async Task<string?> PickFolderAsync()
    {
        try
        {
            var picker = new FolderPicker(AppWindow.Id) { SuggestedStartLocation = PickerLocationId.VideosLibrary };
            var folder = await picker.PickSingleFolderAsync();
            return folder?.Path;
        }
        catch (Exception ex)
        {
            PickerFailed(ex);
            return null;
        }
    }

    private void PickerFailed(Exception ex)
    {
        Program.Report(ex, "Seletor de arquivos", showDialog: false);
        AppendLog($"Não foi possível abrir o seletor ({ex.Message}). Arraste os arquivos para a lista.");
    }

    private async void AddFiles_Click(object sender, RoutedEventArgs e)
    {
        AddPaths(await PickFilesAsync(MediaExtensions));
    }

    private async void AddFolder_Click(object sender, RoutedEventArgs e)
    {
        if (await PickFolderAsync() is { } folder) AddPaths(folder);
    }

    private async void ChooseOutput_Click(object sender, RoutedEventArgs e)
    {
        if (await PickFolderAsync() is { } folder) OutputBox.Text = folder;
    }

    private void RemoveSelected_Click(object sender, RoutedEventArgs e)
    {
        foreach (var item in FileList.SelectedItems.Cast<string>().ToList())
            _files.Remove(item);
        UpdateButtons();
    }

    private void Clear_Click(object sender, RoutedEventArgs e)
    {
        _files.Clear();
        UpdateButtons();
    }

    private void FileList_DragOver(object sender, DragEventArgs e)
    {
        if (e.DataView.Contains(StandardDataFormats.StorageItems))
        {
            e.AcceptedOperation = DataPackageOperation.Copy;
            e.DragUIOverride.Caption = "Adicionar à fila";
        }
    }

    private async void FileList_Drop(object sender, DragEventArgs e)
    {
        if (!e.DataView.Contains(StandardDataFormats.StorageItems)) return;
        var deferral = e.GetDeferral();
        try
        {
            var items = await e.DataView.GetStorageItemsAsync();
            AddPaths(items.Select(i => i.Path).Where(p => !string.IsNullOrEmpty(p)).ToArray());
        }
        finally
        {
            deferral.Complete();
        }
    }

    // ------------------------------------------------------------------ modelo
    private async void ModelBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (ModelBox.SelectedItem is not ComboBoxItem item) return;
        var tag = (string)item.Tag;
        if (tag == CustomModelTag)
        {
            if (!File.Exists(_settings.CustomModelPath))
            {
                string? path = null;
                try
                {
                    var picker = new FileOpenPicker(AppWindow.Id);
                    picker.FileTypeFilter.Add(".pth");
                    picker.FileTypeFilter.Add(".safetensors");
                    path = (await picker.PickSingleFileAsync())?.Path;
                }
                catch (Exception ex)
                {
                    PickerFailed(ex);
                }
                if (string.IsNullOrEmpty(path))
                {
                    ModelBox.SelectedIndex = 0;
                    return;
                }
                _settings.CustomModelPath = path;
            }
            ModelDesc.Text = $"Arquivo: {_settings.CustomModelPath}";
            DenoiseSlider.Visibility = Visibility.Collapsed;
            return;
        }
        var (desc, denoise) = _modelInfo.GetValueOrDefault(tag, ("", false));
        ModelDesc.Text = desc;
        DenoiseSlider.Visibility = denoise ? Visibility.Visible : Visibility.Collapsed;
    }

    private void PreviewToggle_Toggled(object sender, RoutedEventArgs e)
    {
        PreviewSecs.IsEnabled = PreviewToggle.IsOn;
        PreviewStart.IsEnabled = PreviewToggle.IsOn;
    }

    // ------------------------------------------------------------------ execução
    private List<string> BuildArgs()
    {
        var inv = CultureInfo.InvariantCulture;
        var args = new List<string>();
        var modelTag = (ModelBox.SelectedItem as ComboBoxItem)?.Tag as string ?? "anime-video";
        args.AddRange(["--model", modelTag == CustomModelTag ? _settings.CustomModelPath : modelTag]);
        if (DenoiseSlider.Visibility == Visibility.Visible)
            args.AddRange(["--denoise", DenoiseSlider.Value.ToString("0.00", inv)]);
        args.AddRange(ResolutionArgs[Math.Max(0, ResolutionBox.SelectedIndex)]);
        args.AddRange(["--encoder", TagOf(CodecBox, "hevc"), "--cq", ((int)Math.Round(Num(CqBox, 19))).ToString(inv)]);
        args.AddRange(["--preset", TagOf(PresetBox, "p5"), "--container", TagOf(ContainerBox, "mkv")]);
        args.AddRange(["--backend", TagOf(BackendBox, "auto"), "--tile", TagOf(TileBox, "auto"), "--priority", TagOf(PriorityBox, "above")]);
        if (PreviewToggle.IsOn)
        {
            args.AddRange(["--start", Num(PreviewStart, 0).ToString("0.###", inv), "--duration", Num(PreviewSecs, 10).ToString("0.###", inv)]);
            args.AddRange(["--suffix", "_preview"]);
        }
        if (DeinterlaceBox.IsChecked == true) args.Add("--deinterlace");
        if (OverwriteBox.IsChecked == true) args.Add("--overwrite");
        if (!string.IsNullOrWhiteSpace(OutputBox.Text)) args.AddRange(["--output", OutputBox.Text.Trim()]);
        args.AddRange(_files);
        return args;
    }

    private async void Start_Click(object sender, RoutedEventArgs e)
    {
        if (_backend is null || _busy || _files.Count == 0) return;
        SaveSettings();
        SetBusy(true);
        _log.Clear();
        LogBox.Text = "";
        CurrentFileText.Text = "Iniciando...";
        ProgressText.Text = "";
        FileProgress.IsIndeterminate = true;
        QueueProgress.Value = 0;
        var finished = false;

        var code = await _backend.RunAsync(BuildArgs().ToArray(), ev => DispatcherQueue.TryEnqueue(() =>
        {
            switch (ev.Type())
            {
                case "log":
                    AppendLog(ev.Str("msg"));
                    break;
                case "file_started":
                    var total = Math.Max(1, ev.Num("total"));
                    QueueProgress.Value = ev.Num("index") / total;
                    CurrentFileText.Text = $"[{ev.Num("index") + 1:0}/{total:0}] {ev.Str("name")}";
                    FileProgress.IsIndeterminate = true;
                    break;
                case "progress":
                    OnProgress(ev);
                    break;
                case "file_done":
                    AppendLog($"Salvo: {ev.Str("dst")}");
                    break;
                case "file_failed":
                    AppendLog($"ERRO em {Path.GetFileName(ev.Str("src"))}: {ev.Str("error")}");
                    break;
                case "finished":
                    finished = true;
                    OnFinished(ev);
                    break;
            }
        }));

        if (!finished)
        {
            var tail = _backend.StderrTail;
            OnFinishedText(false, $"O motor terminou inesperadamente (código {code}).");
            if (!string.IsNullOrWhiteSpace(tail)) AppendLog(tail);
        }
        SetBusy(false);
    }

    private void OnProgress(JsonElement ev)
    {
        var done = ev.Num("done");
        var total = ev.Num("total");
        var fps = ev.Num("fps");
        if (total > 0)
        {
            FileProgress.IsIndeterminate = false;
            FileProgress.Value = Math.Min(1, done / total);
        }
        var eta = ev.Has("eta") ? FormatTime(ev.Num("eta")) : "--:--:--";
        var pct = total > 0 ? $"{100 * done / total:0}%  •  " : "";
        ProgressText.Text = $"{pct}{done:0}/{(total > 0 ? total.ToString("0") : "?")} quadros  •  {fps:0.00} fps  •  restante {eta}";
    }

    private void OnFinished(JsonElement ev)
    {
        var ok = ev.Bool("ok");
        var msg = ev.Str("message");
        if (ev.Has("seconds") && ev.Num("seconds") > 0) msg += $"  ({FormatTime(ev.Num("seconds"))})";
        OnFinishedText(ok, msg);
    }

    private void OnFinishedText(bool ok, string msg)
    {
        AppendLog(msg);
        CurrentFileText.Text = msg;
        FileProgress.IsIndeterminate = false;
        FileProgress.Value = ok ? 1 : FileProgress.Value;
        if (ok) QueueProgress.Value = 1;
    }

    private async void Cancel_Click(object sender, RoutedEventArgs e)
    {
        if (_backend is null) return;
        CancelButton.IsEnabled = false;
        AppendLog("Cancelando...");
        await _backend.CancelAsync(TimeSpan.FromSeconds(20));
    }

    // ------------------------------------------------------------------ utilidades
    private void SetBusy(bool busy)
    {
        _busy = busy;
        UpdateButtons();
    }

    private void UpdateButtons()
    {
        StartButton.IsEnabled = _platformOk && !_busy && _files.Count > 0;
        CancelButton.IsEnabled = _busy;
        ModelBox.IsEnabled = !_busy;
    }

    private void ShowStatus(InfoBarSeverity severity, string title, string message)
    {
        StatusBar.Severity = severity;
        StatusBar.Title = title;
        StatusBar.Message = message;
    }

    private void AppendLog(string text)
    {
        if (string.IsNullOrEmpty(text)) return;
        _log.AppendLine(text);
        if (_log.Length > 200_000) _log.Remove(0, _log.Length - 150_000);
        LogBox.Text = _log.ToString();
        LogBox.SelectionStart = LogBox.Text.Length;
    }

    private static string FormatTime(double seconds)
    {
        if (double.IsNaN(seconds) || seconds < 0) return "--:--:--";
        var t = TimeSpan.FromSeconds(Math.Round(seconds));
        return $"{(int)t.TotalHours}:{t.Minutes:00}:{t.Seconds:00}";
    }

    private static string TagOf(ComboBox box, string fallback) =>
        (box.SelectedItem as ComboBoxItem)?.Tag as string ?? fallback;

    private static double Num(NumberBox box, double fallback) =>
        double.IsNaN(box.Value) ? fallback : box.Value;

    private static void SelectByTag(ComboBox box, string tag)
    {
        for (var i = 0; i < box.Items.Count; i++)
        {
            if (box.Items[i] is ComboBoxItem { Tag: string t } && t == tag)
            {
                box.SelectedIndex = i;
                return;
            }
        }
    }

    private void ApplySettings()
    {
        var s = _settings;
        DenoiseSlider.Value = s.Denoise;
        ResolutionBox.SelectedIndex = Math.Clamp(s.Resolution, 0, ResolutionArgs.Length - 1);
        SelectByTag(CodecBox, s.Codec);
        CqBox.Value = s.Cq;
        SelectByTag(PresetBox, s.Preset);
        SelectByTag(ContainerBox, s.Container);
        SelectByTag(BackendBox, s.Backend);
        SelectByTag(TileBox, s.Tile);
        SelectByTag(PriorityBox, s.Priority);
        OverwriteBox.IsChecked = s.Overwrite;
        DeinterlaceBox.IsChecked = s.Deinterlace;
        PreviewSecs.Value = s.PreviewSeconds;
        PreviewStart.Value = s.PreviewStart;
        PreviewToggle_Toggled(PreviewToggle, new RoutedEventArgs());
        OutputBox.Text = s.OutputDir;
        if (PresetBox.SelectedIndex < 0) PresetBox.SelectedIndex = 4;   // p5
        if (PriorityBox.SelectedIndex < 0) PriorityBox.SelectedIndex = 1; // acima do normal
        foreach (var box in new[] { CodecBox, ContainerBox, BackendBox, TileBox })
            if (box.SelectedIndex < 0) box.SelectedIndex = 0;
    }

    private void SaveSettings()
    {
        var s = _settings;
        s.Model = (ModelBox.SelectedItem as ComboBoxItem)?.Tag as string ?? s.Model;
        s.Denoise = DenoiseSlider.Value;
        s.Resolution = ResolutionBox.SelectedIndex;
        s.Codec = TagOf(CodecBox, "hevc");
        s.Cq = Num(CqBox, 19);
        s.Preset = TagOf(PresetBox, "p5");
        s.Container = TagOf(ContainerBox, "mkv");
        s.Backend = TagOf(BackendBox, "auto");
        s.Tile = TagOf(TileBox, "auto");
        s.Priority = TagOf(PriorityBox, "above");
        s.Overwrite = OverwriteBox.IsChecked == true;
        s.Deinterlace = DeinterlaceBox.IsChecked == true;
        s.PreviewSeconds = Num(PreviewSecs, 10);
        s.PreviewStart = Num(PreviewStart, 120);
        s.OutputDir = OutputBox.Text;
        s.Save();
    }
}
