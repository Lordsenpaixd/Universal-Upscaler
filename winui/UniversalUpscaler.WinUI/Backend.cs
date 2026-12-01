using System.Diagnostics;
using System.Text;
using System.Text.Json;

namespace UniversalUpscaler.WinUI;

/// <summary>
/// Executa o motor Python (<c>python -m universal_upscaler --json ...</c>) e entrega
/// cada linha JSON do stdout como um <see cref="JsonElement"/>.
/// </summary>
public sealed class Backend
{
    public string PythonPath { get; }
    public string RepoRoot { get; }

    private Process? _current;
    private readonly object _gate = new();
    private readonly Queue<string> _stderrTail = new();

    private Backend(string python, string root)
    {
        PythonPath = python;
        RepoRoot = root;
    }

    /// <summary>Procura a pasta do projeto (com .venv) a partir do .exe, subindo diretórios.</summary>
    public static Backend? Locate()
    {
        var env = Environment.GetEnvironmentVariable("UU_PYTHON");
        if (!string.IsNullOrEmpty(env) && File.Exists(env))
        {
            var root = Path.GetDirectoryName(Path.GetDirectoryName(Path.GetDirectoryName(env)!)!)!;
            return new Backend(env, root);
        }

        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (var i = 0; i < 8 && dir is not null; i++, dir = dir.Parent)
        {
            var python = Path.Combine(dir.FullName, ".venv", "Scripts", "python.exe");
            var package = Path.Combine(dir.FullName, "universal_upscaler");
            if (File.Exists(python) && Directory.Exists(package))
                return new Backend(python, dir.FullName);
        }
        return null;
    }

    /// <summary>Pasta do programa (com install.ps1), mesmo antes de o ambiente Python existir.</summary>
    public static string? FindAppRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (var i = 0; i < 8 && dir is not null; i++, dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, "install.ps1")) && Directory.Exists(Path.Combine(dir.FullName, "universal_upscaler")))
                return dir.FullName;
        }
        return null;
    }

    public bool IsRunning
    {
        get { lock (_gate) return _current is { HasExited: false }; }
    }

    public string StderrTail
    {
        get { lock (_stderrTail) return string.Join(Environment.NewLine, _stderrTail); }
    }

    /// <summary>Executa um comando e chama <paramref name="onEvent"/> para cada evento.</summary>
    public async Task<int> RunAsync(string[] args, Action<JsonElement> onEvent, bool trackAsCurrent = true)
    {
        var psi = new ProcessStartInfo(PythonPath)
        {
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            WorkingDirectory = RepoRoot,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        psi.ArgumentList.Add("-m");
        psi.ArgumentList.Add("universal_upscaler");
        psi.ArgumentList.Add("--json");
        foreach (var a in args)
            psi.ArgumentList.Add(a);
        psi.Environment["PYTHONUTF8"] = "1";
        psi.Environment["PYTHONUNBUFFERED"] = "1";

        var proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
        proc.ErrorDataReceived += (_, e) =>
        {
            if (e.Data is null) return;
            lock (_stderrTail)
            {
                _stderrTail.Enqueue(e.Data);
                while (_stderrTail.Count > 40) _stderrTail.Dequeue();
            }
        };

        lock (_stderrTail) _stderrTail.Clear();
        proc.Start();
        proc.BeginErrorReadLine();
        if (trackAsCurrent)
            lock (_gate) _current = proc;

        try
        {
            string? line;
            while ((line = await proc.StandardOutput.ReadLineAsync()) is not null)
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                JsonElement evt;
                try
                {
                    using var doc = JsonDocument.Parse(line);
                    evt = doc.RootElement.Clone();
                }
                catch (JsonException)
                {
                    evt = JsonSerializer.SerializeToElement(new { type = "log", msg = line });
                }
                onEvent(evt);
            }
            await proc.WaitForExitAsync();
            return proc.ExitCode;
        }
        finally
        {
            if (trackAsCurrent)
                lock (_gate) if (ReferenceEquals(_current, proc)) _current = null;
            proc.Dispose();
        }
    }

    /// <summary>Pede cancelamento educado ("cancel" no stdin); força o encerramento se demorar.</summary>
    public async Task CancelAsync(TimeSpan grace)
    {
        Process? proc;
        lock (_gate) proc = _current;
        if (proc is null) return;
        try
        {
            await proc.StandardInput.WriteLineAsync("cancel");
            await proc.StandardInput.FlushAsync();
        }
        catch (Exception) { /* processo já terminou */ }

        var waited = Task.Delay(grace);
        var exited = proc.WaitForExitAsync();
        if (await Task.WhenAny(waited, exited) == waited)
        {
            try { proc.Kill(entireProcessTree: true); } catch (Exception) { }
        }
    }

    /// <summary>Encerra imediatamente (ao fechar a janela).</summary>
    public void Kill()
    {
        Process? proc;
        lock (_gate) proc = _current;
        try { proc?.Kill(entireProcessTree: true); } catch (Exception) { }
    }
}

/// <summary>Leitura tolerante de campos dos eventos.</summary>
public static class Evt
{
    public static string Type(this JsonElement e) => e.Str("type");

    public static string Str(this JsonElement e, string name) =>
        e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() ?? "" :
        e.TryGetProperty(name, out v) && v.ValueKind is not (JsonValueKind.Null or JsonValueKind.Undefined) ? v.ToString() : "";

    public static double Num(this JsonElement e, string name, double fallback = 0) =>
        e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : fallback;

    public static bool Bool(this JsonElement e, string name) =>
        e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.True;

    public static bool Has(this JsonElement e, string name) =>
        e.TryGetProperty(name, out var v) && v.ValueKind is not (JsonValueKind.Null or JsonValueKind.Undefined);
}
